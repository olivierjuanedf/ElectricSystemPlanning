import json
import os
import tempfile
from datetime import datetime
import pandas as pd
import pypsa
import pytest

from src.common.techno_economic import (
    calc_crf,
    calc_annualized_capex_per_mw,
    compute_country_fixed_costs,
    compute_country_annualized_capex,
    compute_system_fixed_costs,
    get_network_installed_capacities_per_country,
    get_network_interco_capacities,
    load_fixed_costs_reference,
    normalize_tech_name,
    DEFAULT_TECH_PARAMS,
    DEFAULT_FIXED_COSTS_DATA,
    INTERCO_COSTS,
)
from src.include.uc_postprocessing import UCOptimalSolution, UCSummaryMetrics


class TestTechnoEconomicFormulas:
    def test_calc_crf(self):
        # Edge cases
        assert calc_crf(wacc=0.0, lifetime=20) == 0.05
        assert calc_crf(wacc=-0.01, lifetime=20) == 0.05

        # Nuclear: 4% WACC, 60 years
        crf_nuclear = calc_crf(wacc=0.04, lifetime=60)
        assert 0.0441 < crf_nuclear < 0.0443

        # Solar PV: 5% WACC, 20 years
        crf_solar = calc_crf(wacc=0.05, lifetime=20)
        assert 0.0801 < crf_solar < 0.0804

        # Wind offshore: 8% WACC, 25 years
        crf_windoff = calc_crf(wacc=0.08, lifetime=25)
        assert 0.0936 < crf_windoff < 0.0938

    def test_calc_annualized_capex_per_mw(self):
        ann_solar = calc_annualized_capex_per_mw(capex_eur_per_mw=500e3, wacc=0.05, lifetime=20)
        assert 40100 < ann_solar < 40150  # ~40,121 €/MW/yr

    def test_normalize_tech_name(self):
        assert normalize_tech_name("Demand_Side_Response_Capacity") == "dsr"
        assert normalize_tech_name("others_non-renewable") == "others_fatal"
        assert normalize_tech_name("solar_pv") == "solar_pv"


class TestFixedCostsDataLoader:
    def test_load_fixed_costs_reference_from_csv(self):
        tech_costs, interco_costs = load_fixed_costs_reference()
        assert "wind_onshore" in tech_costs
        assert "solar_pv" in tech_costs
        assert "nuclear" in tech_costs
        assert "batteries" in tech_costs

        # Check values matching EEELISA_Fixed_Costs.csv
        assert tech_costs["wind_onshore"]["annualized_capex"] == 85142.0
        assert tech_costs["wind_onshore"]["fom"] == 14000.0
        assert tech_costs["wind_onshore"]["total_fixed_cost"] == 99142.0

        assert tech_costs["nuclear"]["annualized_capex"] == 198908.0
        assert tech_costs["nuclear"]["fom"] == 115000.0

        assert interco_costs["annualized_capex"] == 67439.0
        assert interco_costs["fom"] == 10000.0
        assert interco_costs["total_fixed_cost"] == 77439.0

    def test_compute_country_fixed_costs(self):
        caps = {
            "solar_pv": 1000.0,  # 1000 MW * 40121 €/MW/yr = 40.121 M€/yr
            "wind_onshore": 2000.0,  # 2000 MW * 85142 €/MW/yr = 170.284 M€/yr
            "failure": 5000.0,  # should be ignored
        }
        res = compute_country_fixed_costs(caps)
        assert res["annualized_capex_eur"] > 0
        assert res["fom_eur"] > 0
        assert res["total_fixed_cost_eur"] == res["annualized_capex_eur"] + res["fom_eur"]

    def test_compute_country_annualized_capex_backward_compat(self):
        capacities = {
            "nuclear": 1000.0,  # 1000 MW * 4.5 M€/MW = 4500 M€
            "solar_pv": 2000.0,  # 2000 MW * 0.5 M€/MW = 1000 M€
            "failure": 100000.0,
        }
        overnight_eur, annualized_eur = compute_country_annualized_capex(capacities=capacities)
        assert overnight_eur == 5500e6
        annualized_m_yr = annualized_eur / 1e6
        assert 270.0 < annualized_m_yr < 290.0


class TestSystemFixedCostsWithPyPSA:
    def _create_mock_network(self) -> pypsa.Network:
        n = pypsa.Network()
        n.set_snapshots(pd.date_range("1900-01-01 00:00", "1900-01-01 03:00", freq="1h"))
        n.add("Bus", "fra")
        n.add("Bus", "ger")
        n.add("Carrier", "solar", co2_emissions=0.0)
        n.add("Carrier", "wind", co2_emissions=0.0)

        # Generators
        n.add("Generator", "fra_solar_pv", bus="fra", carrier="solar", p_nom=1000.0, marginal_cost=0.0)
        n.add("Generator", "ger_wind_onshore", bus="ger", carrier="wind", p_nom=2000.0, marginal_cost=0.0)
        n.add("Generator", "fra_failure", bus="fra", carrier="failure", p_nom=10000.0, marginal_cost=10000.0)

        # Storage
        n.add("StorageUnit", "fra_batteries", bus="fra", p_nom=500.0, max_hours=4.0)

        # Link
        n.add("Link", "fra2ger", bus0="fra", bus1="ger", p_nom=3000.0)
        return n

    def test_extract_capacities(self):
        n = self._create_mock_network()
        country_capas = get_network_installed_capacities_per_country(n)
        assert "france" in country_capas
        assert country_capas["france"]["solar_pv"] == 1000.0
        assert country_capas["france"]["batteries"] == 500.0
        assert "failure" not in country_capas["france"]

        assert "germany" in country_capas
        assert country_capas["germany"]["wind_onshore"] == 2000.0

        interco_capas = get_network_interco_capacities(n)
        assert interco_capas["fra2ger"] == 3000.0

    def test_compute_system_fixed_costs(self):
        n = self._create_mock_network()
        fc = compute_system_fixed_costs(network=n)

        assert "france" in fc["per_country_annualized_capex"]
        assert "germany" in fc["per_country_annualized_capex"]
        assert fc["total_annualized_capex"] > 0
        assert fc["total_fom_cost"] > 0
        assert fc["total_interco_fixed_cost"] > 0
        assert fc["total_fixed_cost"] > fc["total_annualized_capex"]

    def test_set_uc_summary_metrics_integration(self):
        n = self._create_mock_network()
        solution = UCOptimalSolution(network_name="test_net")
        # Fake optimal decisions
        solution.prod = pd.DataFrame(
            {"fra_solar_pv": [500.0] * 4, "ger_wind_onshore": [1000.0] * 4, "fra_failure": [0.0] * 4},
            index=n.snapshots,
        )

        # Without fixed costs
        metrics_no_fc = solution.set_uc_summary_metrics(
            network=n, total_cost=1e6, failure_penalty=1e5, compute_fixed_costs=False
        )
        assert metrics_no_fc.total_fixed_cost is None
        assert metrics_no_fc.total_annualized_capex is None
        repr_no_fc = str(metrics_no_fc)
        assert "Total annualized CAPEX" not in repr_no_fc

        # With fixed costs
        metrics_fc = solution.set_uc_summary_metrics(
            network=n, total_cost=1e6, failure_penalty=1e5, compute_fixed_costs=True
        )
        assert metrics_fc.total_fixed_cost is not None
        assert metrics_fc.total_annualized_capex is not None
        assert metrics_fc.total_fom_cost is not None
        assert metrics_fc.total_system_cost is not None
        assert metrics_fc.per_country_annualized_capex is not None

        repr_fc = str(metrics_fc)
        assert "Total annualized CAPEX" in repr_fc
        assert "Total Fixed O&M (FOM)" in repr_fc
        assert "Total system cost" in repr_fc

        # Check JSON dump
        metrics_fc.json_dump(
            year=2033, climatic_year=1989, start_horizon=datetime(1900, 1, 1), toy_model_output=True
        )
        from src.common.long_term_uc_io import get_uc_summary_file
        summary_file = get_uc_summary_file(
            country="europe", year=2033, climatic_year=1989, start_horizon=datetime(1900, 1, 1), toy_model_output=True
        )
        assert os.path.isfile(summary_file)
        with open(summary_file, "r") as f:
            dumped = json.load(f)
        assert "total_annualized_capex" in dumped
        assert "total_fixed_cost" in dumped
        assert "total_fom_cost" in dumped
        assert "total_system_cost" in dumped
        assert "per_country_annualized_capex" in dumped
        try:
            os.remove(summary_file)
        except OSError:
            pass
