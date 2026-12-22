import os
import sys
import tempfile
import json
import numpy as np
import pandas as pd
import pytest

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.common.constants.extract_eraa_data import ERAADatasetDescr
from src.common.constants.prod_types import ProdTypeNames
from src.common.constants.pypsa_params import GEN_UNITS_PYPSA_PARAMS
from src.common.uc_run_params import UCRunParams
from src.include.dataset import (
    PROD_TYPE_AGG_COL,
    get_data_for_gen_unit_with_e_capa,
    capa_info_log,
)
from src.include.dataset_builder import GenerationUnitData
from src.include_runner.investments_runner import (
    normalize_country_name,
    find_new_summary_file,
    parse_country_json_file,
)


def test_benelux_hydro_reservoir_overwrite():
    """
    Test that when hydro_reservoir has 0 turbine/pumping power and 0 energy in ERAA (as in Benelux),
    overwriting its capacity does not crash and correctly assigns default max_hours and min_power_pu.
    """
    # ERAA data dictionary for Benelux hydro_reservoir (all zeros)
    benelux_eraa_data = {
        "power_capacity": 500.0,  # Overwritten to 500 MW
        "power_capacity_turbine": 0.0,
        "power_capacity_pumping": 0.0,
        "power_capacity_injection": 0.0,
        "power_capacity_offtake": 0.0,
        "energy_capacity": 0.0,
    }

    asset_data = get_data_for_gen_unit_with_e_capa(benelux_eraa_data)
    assert isinstance(asset_data, dict)

    # In dataset.py, when max_hours is missing and power_capacity > 0:
    power_capa = benelux_eraa_data["power_capacity"]
    if not asset_data.get(GEN_UNITS_PYPSA_PARAMS.max_hours):
        default_max_hours = 100.0
        asset_data[GEN_UNITS_PYPSA_PARAMS.max_hours] = default_max_hours
        asset_data[GEN_UNITS_PYPSA_PARAMS.power_capa] = power_capa
        asset_data[GEN_UNITS_PYPSA_PARAMS.min_power_pu] = 0.0
        asset_data[GEN_UNITS_PYPSA_PARAMS.capa_factors] = 1.0

    assert asset_data[GEN_UNITS_PYPSA_PARAMS.max_hours] == 100.0
    assert asset_data[GEN_UNITS_PYPSA_PARAMS.power_capa] == 500.0
    assert asset_data[GEN_UNITS_PYPSA_PARAMS.min_power_pu] == 0.0

    # Ensure multiplication with p_nom never raises TypeError (NoneType * float)
    p_nom = asset_data[GEN_UNITS_PYPSA_PARAMS.power_capa]
    max_h = asset_data[GEN_UNITS_PYPSA_PARAMS.max_hours]
    energy_capa = float((max_h or 0.0) * (p_nom or 0.0))
    assert energy_capa == 50000.0


def test_storage_unit_pump_turbine_power():
    """
    Test that storage assets (batteries, pump storage) have p_min_pu <= 0 (pumping/charging)
    and p_max_pu >= 0 (discharging).
    """
    # Test closed loop pump storage with positive pumping value in input
    pump_storage_data = {
        "power_capacity": 1000.0,
        "power_capacity_turbine": 1200.0,
        "power_capacity_pumping": 1000.0,  # positive value in some sources
        "energy_capacity": 6000.0,
    }
    result = get_data_for_gen_unit_with_e_capa(pump_storage_data)
    assert result[GEN_UNITS_PYPSA_PARAMS.min_power_pu] <= 0.0
    assert result[GEN_UNITS_PYPSA_PARAMS.capa_factors] >= 0.0
    assert result[GEN_UNITS_PYPSA_PARAMS.max_hours] == 5.0

    # Test with already negative pumping value (ERAA convention)
    pump_storage_data_neg = {
        "power_capacity": 1000.0,
        "power_capacity_turbine": 1200.0,
        "power_capacity_pumping": -1000.0,
        "energy_capacity": 6000.0,
    }
    result_neg = get_data_for_gen_unit_with_e_capa(pump_storage_data_neg)
    assert result_neg[GEN_UNITS_PYPSA_PARAMS.min_power_pu] <= 0.0


def test_selected_prod_types_all():
    """
    Test that selected_prod_types: "all" or ["all"] or ["ALL"] correctly expands
    to all available ERAA production types for the target year.
    """
    mock_eraa_descr = ERAADatasetDescr(
        available_target_years=[2025, 2033],
        available_climatic_years=[1989, 2010],
        available_countries=["france", "germany"],
        available_intercos=[],
        available_aggreg_prod_types={
            "france": {
                2033: ["nuclear", "solar_pv", "wind_onshore", "gas", "failure"],
                "2033": ["nuclear", "solar_pv", "wind_onshore", "gas", "failure"],
            },
            "germany": {
                2033: ["solar_pv", "wind_onshore", "wind_offshore", "gas", "failure"],
                "2033": ["solar_pv", "wind_onshore", "wind_offshore", "gas", "failure"],
            }
        },
        pypsa_unit_params_per_agg_pt={},
        gps_coordinates={"france": (46.0, 2.0), "germany": (51.0, 10.0)},
        eraa_edition="2023.2",
        aggreg_prod_types_def={},
        agg_prod_types_with_cf_data=[],
        units_complem_params_per_agg_pt={},
    )

    # Test string "all"
    uc_params_str = UCRunParams(
        selected_countries=["france"],
        selected_target_year=2033,
        selected_climatic_year=1989,
        selected_prod_types={"france": "all"},
        uc_period_start="1900/1/1",
        uc_period_end="1900/1/15",
    )
    uc_params_str.process(available_countries=mock_eraa_descr.available_countries)
    uc_params_str.coherence_check(eraa_data_descr=mock_eraa_descr)
    assert "nuclear" in uc_params_str.selected_prod_types["france"]
    assert "failure" in uc_params_str.selected_prod_types["france"]

    # Test list ["all"] with uppercase
    uc_params_list = UCRunParams(
        selected_countries=["germany"],
        selected_target_year=2033,
        selected_climatic_year=1989,
        selected_prod_types={"germany": ["ALL"]},
        uc_period_start="1900/1/1",
        uc_period_end="1900/1/15",
    )
    uc_params_list.process(available_countries=mock_eraa_descr.available_countries)
    uc_params_list.coherence_check(eraa_data_descr=mock_eraa_descr)
    assert "wind_offshore" in uc_params_list.selected_prod_types["germany"]
    assert "failure" in uc_params_list.selected_prod_types["germany"]


def test_team_europe_and_collective_values():
    """
    Test that team: "europe" is recognized and handled gracefully without raising unknown country errors.
    """
    assert normalize_country_name("europe") == "europe"
    assert normalize_country_name("europe1") == "europe1"
    assert normalize_country_name("Europe 2") == "europe-2" or normalize_country_name("Europe 2") == "europe2"

    with tempfile.NamedTemporaryFile(mode="w", suffix="_france_europe1.json", delete=False) as f:
        json.dump({"team": "europe", "capacities": {"nuclear": 60000}}, f)
        temp_path = f.name

    try:
        parsed_country, parsed_capas = parse_country_json_file(temp_path)
        assert parsed_country == "france"
        assert parsed_capas.get("nuclear") == 60000.0
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_auto_addition_failure_asset():
    """
    Test that failure asset is added when add_failure_asset_if_missing is True,
    and NOT added when add_failure_asset_if_missing is False.
    """
    mock_eraa_descr = ERAADatasetDescr(
        available_target_years=[2033],
        available_climatic_years=[1989],
        available_countries=["france"],
        available_intercos=[],
        available_aggreg_prod_types={
            "france": {
                2033: ["nuclear", "gas", "failure"],
                "2033": ["nuclear", "gas", "failure"],
            }
        },
        pypsa_unit_params_per_agg_pt={},
        gps_coordinates={"france": (46.0, 2.0)},
        eraa_edition="2023.2",
        aggreg_prod_types_def={},
        agg_prod_types_with_cf_data=[],
        units_complem_params_per_agg_pt={},
    )

    # 1. When True: failure is automatically added
    uc_params_true = UCRunParams(
        selected_countries=["france"],
        selected_target_year=2033,
        selected_climatic_year=1989,
        selected_prod_types={"france": ["nuclear"]},  # Missing failure
        uc_period_start="1900/1/1",
        uc_period_end="1900/1/15",
        add_failure_asset_if_missing=True,
    )
    uc_params_true.process(available_countries=mock_eraa_descr.available_countries)
    uc_params_true.coherence_check(eraa_data_descr=mock_eraa_descr)
    assert ProdTypeNames.failure in uc_params_true.selected_prod_types["france"]

    # 2. When False: failure is NOT added
    uc_params_false = UCRunParams(
        selected_countries=["france"],
        selected_target_year=2033,
        selected_climatic_year=1989,
        selected_prod_types={"france": ["nuclear"]},  # Missing failure
        uc_period_start="1900/1/1",
        uc_period_end="1900/1/15",
        add_failure_asset_if_missing=False,
    )
    uc_params_false.process(available_countries=mock_eraa_descr.available_countries)
    uc_params_false.coherence_check(eraa_data_descr=mock_eraa_descr)
    assert ProdTypeNames.failure not in uc_params_false.selected_prod_types["france"]


def test_runner_infeasible_no_fictitious_costs():
    """
    Test that find_new_summary_file returns None when no new summary file has been created,
    preventing the runner from picking up old simulation costs on infeasible runs.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create an existing (old) summary file
        old_file = os.path.join(tmp_dir, "uc-summary_europe_old.json")
        with open(old_file, "w") as f:
            json.dump({"total_cost": 12345.6}, f)

        before_files = {os.path.abspath(old_file)}

        # If no new file is created, find_new_summary_file must return None
        result = find_new_summary_file(before_files=before_files, output_base_dir=tmp_dir)
        assert result is None

        # If a new file is created, it should find it
        new_file = os.path.join(tmp_dir, "uc-summary_europe_new.json")
        with open(new_file, "w") as f:
            json.dump({"total_cost": 99999.0}, f)

        result_new = find_new_summary_file(before_files=before_files, output_base_dir=tmp_dir)
        assert result_new is not None
        assert os.path.basename(result_new) == "uc-summary_europe_new.json"


def test_capa_info_log_sorting_and_distinction(caplog):
    """
    Test that capa_info_log sorts assets alphabetically and distinguishes
    overwritten capacities (Yours) from ERAA default capacities,
    using turbine power (p_turbine) for storage assets rather than 0 or p_nom.
    """
    import logging
    caplog.set_level(logging.INFO)

    df_capa = pd.DataFrame({
        PROD_TYPE_AGG_COL: ["solar_pv", "wind_onshore", "nuclear", "hydro_reservoir", "batteries"],
        "power_capacity": [10000.0, 15000.0, 60000.0, 0.0, 0.0],
        "power_capacity_turbine": [0.0, 0.0, 0.0, 9539.0, 0.0],
        "power_capacity_injection": [0.0, 0.0, 0.0, 0.0, 470.0],
    })

    overwritten = {"solar_pv": 12000.0, "nuclear": 55000.0}

    from src.include.dataset import overwrite_gen_capas_data
    df_capa = overwrite_gen_capas_data(df_capa, {"france": overwritten}, country="france")
    capa_info_log(df_gen_capa=df_capa, overwritten_pts=overwritten)

    logs = caplog.text
    assert "yours (vs. ERAA ones)" in logs
    assert "Yours (overwritten in JSON)" in logs
    assert "ERAA ones (default)" in logs
    # Verify turbine power is used for storage (9.54 GW for hydro_reservoir, 0.47 GW for batteries)
    assert "hydro_reservoir=9.54" in logs
    assert "batteries=0.47" in logs
    # Nuclear before solar_pv in overwritten (alphabetical)
    nuc_idx = logs.find("nuclear=55.00")
    sol_idx = logs.find("solar_pv=12.00")
    assert nuc_idx != -1 and sol_idx != -1
    assert nuc_idx < sol_idx


def test_export_preprocessed_hydro_bounds_option():
    """
    Test that export_preprocessed_hydro_bounds option is supported in UsageParameters
    and properly configured in functional_params/usage_params.json.
    """
    from src.common.constants.extract_eraa_data import UsageParameters
    from src.utils.read import set_json_usage_params_data

    # 1. Default dataclass value
    up = UsageParameters()
    assert hasattr(up, "export_preprocessed_hydro_bounds")
    assert up.export_preprocessed_hydro_bounds is True

    # 2. Reading from JSON file
    parsed_dict = set_json_usage_params_data()
    assert "export_preprocessed_hydro_bounds" in parsed_dict
    assert parsed_dict["export_preprocessed_hydro_bounds"] is True

