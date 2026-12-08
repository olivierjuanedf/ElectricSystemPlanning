"""
Techno-economic parameters and fixed / investment costs computation.

Data source:
- Camille Mégy's reference dataset: data/ERAA_2023-2/EEELISA_Fixed_Costs.csv
- Fallback parameters based on technology_datacrunch.json and reference techno-economic data
"""

import csv
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pypsa

from src.common.constants.countries import TRIGRAMS_TO_COUNTRIES
from src.common.constants.prod_types import get_country_from_unit_name, get_prod_type_from_unit_name
from src.utils.dir_utils import find_project_root

DEFAULT_FIXED_COSTS_CSV_PATH = "data/ERAA_2023-2/EEELISA_Fixed_Costs.csv"

# Reference techno-economic parameters (CAPEX €/MW, Lifetime years, WACC fraction)
DEFAULT_TECH_PARAMS: Dict[str, Dict[str, float]] = {
    "nuclear": {"CAPEX": 4500e3, "Lifetime": 60, "WACC": 0.04, "FOM": 115e3},
    "solar_pv": {"CAPEX": 500e3, "Lifetime": 20, "WACC": 0.05, "FOM": 14e3},
    "wind_onshore": {"CAPEX": 1200e3, "Lifetime": 25, "WACC": 0.05, "FOM": 14e3},
    "wind_offshore": {"CAPEX": 2200e3, "Lifetime": 25, "WACC": 0.08, "FOM": 31e3},
    "hydro_run_of_river": {"CAPEX": 1600e3, "Lifetime": 50, "WACC": 0.04, "FOM": 8e3},
    "hydro_reservoir": {"CAPEX": 2000e3, "Lifetime": 50, "WACC": 0.04, "FOM": 30e3},
    "hydro_pondage": {"CAPEX": 1600e3, "Lifetime": 50, "WACC": 0.04, "FOM": 15e3},
    "hydro_pump_storage_closed_loop": {"CAPEX": 1800e3, "Lifetime": 40, "WACC": 0.05, "FOM": 15e3},
    "hydro_pump_storage_open_loop": {"CAPEX": 1500e3, "Lifetime": 40, "WACC": 0.05, "FOM": 15e3},
    "batteries": {"CAPEX": 1200e3, "Lifetime": 15, "WACC": 0.06, "FOM": 30e3},
    "dsr": {"CAPEX": 50e3, "Lifetime": 10, "WACC": 0.05, "FOM": 0.0},
    "gas": {"CAPEX": 1000e3, "Lifetime": 30, "WACC": 0.08, "FOM": 16.5e3},  # average CCGT / OCGT
    "oil": {"CAPEX": 500e3, "Lifetime": 20, "WACC": 0.08, "FOM": 10e3},
    "coal": {"CAPEX": 1800e3, "Lifetime": 35, "WACC": 0.08, "FOM": 40e3},
    "hard_coal": {"CAPEX": 1800e3, "Lifetime": 35, "WACC": 0.08, "FOM": 40e3},
    "lignite": {"CAPEX": 1800e3, "Lifetime": 35, "WACC": 0.08, "FOM": 40e3},
    "biofuel": {"CAPEX": 1500e3, "Lifetime": 40, "WACC": 0.08, "FOM": 40e3},
    "others_fatal": {"CAPEX": 1000e3, "Lifetime": 25, "WACC": 0.05, "FOM": 30e3},
    "failure": {"CAPEX": 0.0, "Lifetime": 1, "WACC": 0.0, "FOM": 0.0},
}

# Reference precomputed annualized investment and FOM from EEELISA_Fixed_Costs.csv (€/MW/year)
DEFAULT_FIXED_COSTS_DATA: Dict[str, Dict[str, float]] = {
    "wind_onshore": {"annualized_capex": 85142.0, "fom": 14000.0, "overnight": 1200e3},
    "wind_offshore": {"annualized_capex": 206093.0, "fom": 31000.0, "overnight": 2200e3},
    "solar_pv": {"annualized_capex": 40121.0, "fom": 14000.0, "overnight": 500e3},
    "nuclear": {"annualized_capex": 198908.0, "fom": 115000.0, "overnight": 4500e3},
    "gas": {"annualized_capex": 71061.5, "fom": 16500.0, "overnight": 800e3},
    "oil": {"annualized_capex": 50926.0, "fom": 10000.0, "overnight": 500e3},
    "coal": {"annualized_capex": 154445.0, "fom": 40000.0, "overnight": 1800e3},
    "hard_coal": {"annualized_capex": 154445.0, "fom": 40000.0, "overnight": 1800e3},
    "lignite": {"annualized_capex": 154445.0, "fom": 40000.0, "overnight": 1800e3},
    "biofuel": {"annualized_capex": 125790.0, "fom": 40000.0, "overnight": 1500e3},
    "hydro_pondage": {"annualized_capex": 42745.0, "fom": 15000.0, "overnight": 918256.0},
    "hydro_reservoir": {"annualized_capex": 42745.0, "fom": 30000.0, "overnight": 918256.0},
    "hydro_run_of_river": {"annualized_capex": 74480.0, "fom": 8000.0, "overnight": 1600e3},
    "hydro_pump_storage_closed_loop": {"annualized_capex": 46550.0, "fom": 15000.0, "overnight": 1000000.0},
    "hydro_pump_storage_open_loop": {"annualized_capex": 46550.0, "fom": 15000.0, "overnight": 1000000.0},
    "others_fatal": {"annualized_capex": 118446.0, "fom": 30000.0, "overnight": 1669498.0},
    "others_renewable": {"annualized_capex": 118446.0, "fom": 30000.0, "overnight": 1669498.0},
    "others_non-renewable": {"annualized_capex": 118446.0, "fom": 30000.0, "overnight": 1669498.0},
    "batteries": {"annualized_capex": 113362.0, "fom": 30000.0, "overnight": 1101689.0},
    "dsr": {"annualized_capex": 0.0, "fom": 0.0, "overnight": 0.0},
    "demand_side_response_capacity": {"annualized_capex": 0.0, "fom": 0.0, "overnight": 0.0},
    "failure": {"annualized_capex": 0.0, "fom": 0.0, "overnight": 0.0},
}

# Interconnection reference costs from EEELISA_Fixed_Costs.csv (€/MW/year)
INTERCO_COSTS: Dict[str, float] = {
    "annualized_capex": 67439.0,
    "fom": 10000.0,
    "total_fixed_cost": 77439.0,
}


def calc_crf(wacc: float, lifetime: int) -> float:
    """
    Capital Recovery Factor (CRF) / annuity factor:
    CRF = wacc * (1 + wacc)^lifetime / ((1 + wacc)^lifetime - 1)
    """
    if wacc <= 0 or lifetime <= 0:
        return 1.0 / max(lifetime, 1)
    return wacc * ((1.0 + wacc) ** lifetime) / (((1.0 + wacc) ** lifetime) - 1.0)


def calc_annualized_capex_per_mw(capex_eur_per_mw: float, wacc: float, lifetime: int) -> float:
    """Calculate annualized CAPEX in EUR / MW / year."""
    crf = calc_crf(wacc=wacc, lifetime=lifetime)
    return capex_eur_per_mw * crf


def normalize_tech_name(tech: str) -> str:
    """Normalize technology name to match cost reference keys."""
    norm = tech.lower().strip()
    if norm in ("demand_side_response", "demand_side_response_capacity"):
        return "dsr"
    if norm in ("others_non-renewable", "others_renewable"):
        return "others_fatal"
    if norm in ("hard coal", "hardcoal"):
        return "hard_coal"
    return norm


def load_fixed_costs_reference(csv_path: Optional[str] = None) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    Load techno-economic reference costs from EEELISA_Fixed_Costs.csv.
    Falls back gracefully to DEFAULT_FIXED_COSTS_DATA if the file is not accessible.

    Returns:
        (tech_fixed_costs, interco_fixed_costs)
    """
    if csv_path is None:
        csv_path = DEFAULT_FIXED_COSTS_CSV_PATH

    if not os.path.isabs(csv_path):
        root = find_project_root(Path(__file__).resolve())
        candidate = os.path.join(root, csv_path)
        if os.path.isfile(candidate):
            csv_path = candidate

    tech_costs: Dict[str, Dict[str, float]] = {k: dict(v) for k, v in DEFAULT_FIXED_COSTS_DATA.items()}
    interco_costs: Dict[str, float] = dict(INTERCO_COSTS)

    if not os.path.isfile(csv_path):
        return tech_costs, interco_costs

    try:
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) > 11:
                    raw_tech = row[9].strip()
                    if raw_tech:
                        norm_key = normalize_tech_name(raw_tech)
                        if norm_key == "interconnexions":
                            try:
                                interco_costs["annualized_capex"] = float(row[10].strip())
                                interco_costs["fom"] = float(row[11].strip())
                                interco_costs["total_fixed_cost"] = (
                                    interco_costs["annualized_capex"] + interco_costs["fom"]
                                )
                            except ValueError:
                                pass
                        else:
                            try:
                                ann_capex = float(row[10].strip())
                                fom = float(row[11].strip())
                                if norm_key not in tech_costs:
                                    tech_costs[norm_key] = {}
                                tech_costs[norm_key]["annualized_capex"] = ann_capex
                                tech_costs[norm_key]["fom"] = fom
                                tech_costs[norm_key]["total_fixed_cost"] = ann_capex + fom
                                if norm_key in DEFAULT_TECH_PARAMS:
                                    tech_costs[norm_key]["overnight"] = DEFAULT_TECH_PARAMS[norm_key]["CAPEX"]
                            except ValueError:
                                pass
    except Exception as e:
        logging.warning(f"Could not parse fixed costs from {csv_path}: {e}. Using fallback defaults.")

    for k, v in tech_costs.items():
        if "total_fixed_cost" not in v and "annualized_capex" in v and "fom" in v:
            v["total_fixed_cost"] = v["annualized_capex"] + v["fom"]

    return tech_costs, interco_costs


def get_network_installed_capacities_per_country(network: pypsa.Network) -> Dict[str, Dict[str, float]]:
    """
    Extract installed capacities (p_nom in MW) per country and per technology
    from a PyPSA network (generators + storage units, excluding failure units).
    """
    country_capas: Dict[str, Dict[str, float]] = {}

    def ensure_country_tech(country: str, tech: str, mw: float):
        norm_c = country.lower().strip()
        norm_t = normalize_tech_name(tech)
        if norm_t == "failure":
            return
        if norm_c not in country_capas:
            country_capas[norm_c] = {}
        country_capas[norm_c][norm_t] = country_capas[norm_c].get(norm_t, 0.0) + float(mw)

    # 1. Generators
    if hasattr(network, "generators") and network.generators is not None and len(network.generators) > 0:
        for unit_name, row in network.generators.iterrows():
            if str(unit_name).endswith("_failure"):
                continue
            bus_str = str(row.get("bus", "")).lower()
            country = TRIGRAMS_TO_COUNTRIES.get(bus_str, bus_str)
            tech = get_prod_type_from_unit_name(str(unit_name))
            p_nom = float(row.get("p_nom", 0.0))
            if p_nom > 0:
                ensure_country_tech(country, tech, p_nom)

    # 2. Storage units
    if hasattr(network, "storage_units") and network.storage_units is not None and len(network.storage_units) > 0:
        for unit_name, row in network.storage_units.iterrows():
            bus_str = str(row.get("bus", "")).lower()
            country = TRIGRAMS_TO_COUNTRIES.get(bus_str, bus_str)
            tech = get_prod_type_from_unit_name(str(unit_name))
            p_nom = float(row.get("p_nom", 0.0))
            if p_nom > 0:
                ensure_country_tech(country, tech, p_nom)

    return country_capas


def get_network_interco_capacities(network: pypsa.Network) -> Dict[str, float]:
    """
    Extract nominal capacity (MW) for each interconnection link in network.links.
    """
    interco_capas: Dict[str, float] = {}
    if hasattr(network, "links") and network.links is not None and len(network.links) > 0:
        for link_name, row in network.links.iterrows():
            p_nom = float(row.get("p_nom", 0.0))
            if p_nom > 0:
                interco_capas[str(link_name)] = p_nom
    return interco_capas


def compute_country_fixed_costs(
    capacities: Dict[str, float],
    tech_costs: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """
    Compute total overnight CAPEX, annualized CAPEX, FOM, and total fixed costs (in EUR)
    for a country's capacity dictionary (tech -> MW).

    Returns dict with keys:
        'overnight_eur', 'annualized_capex_eur', 'fom_eur', 'total_fixed_cost_eur'
    """
    if tech_costs is None:
        tech_costs, _ = load_fixed_costs_reference()

    tot_overnight = 0.0
    tot_annualized = 0.0
    tot_fom = 0.0

    for tech, capa_mw in capacities.items():
        if capa_mw <= 0:
            continue
        norm_t = normalize_tech_name(tech)
        if norm_t == "failure":
            continue

        cost_info = tech_costs.get(norm_t, DEFAULT_FIXED_COSTS_DATA.get(norm_t, {}))
        ann_per_mw = cost_info.get("annualized_capex", 0.0)
        fom_per_mw = cost_info.get("fom", 0.0)
        overnight_per_mw = cost_info.get("overnight", DEFAULT_TECH_PARAMS.get(norm_t, {}).get("CAPEX", 0.0))

        tot_overnight += capa_mw * overnight_per_mw
        tot_annualized += capa_mw * ann_per_mw
        tot_fom += capa_mw * fom_per_mw

    return {
        "overnight_eur": tot_overnight,
        "annualized_capex_eur": tot_annualized,
        "fom_eur": tot_fom,
        "total_fixed_cost_eur": tot_annualized + tot_fom,
    }


def compute_country_annualized_capex(
    capacities: Dict[str, float],
    tech_data_path: Optional[str] = None,
) -> Tuple[float, float]:
    """
    Backward-compatible helper function matching the signature used in investments_runner.py.
    Returns: (total_overnight_capex_eur, total_annualized_capex_eur)
    """
    total_overnight = 0.0
    total_annualized = 0.0

    for asset, capa_mw in capacities.items():
        if capa_mw <= 0 or asset == "failure":
            continue

        norm_t = normalize_tech_name(asset)
        params = DEFAULT_TECH_PARAMS.get(norm_t)
        if not params:
            continue

        capex_per_mw = float(params.get("CAPEX", 0.0))
        lifetime = int(params.get("Lifetime", 25))
        wacc = float(params.get("WACC", 0.05))

        total_overnight += capa_mw * capex_per_mw
        total_annualized += capa_mw * calc_annualized_capex_per_mw(capex_per_mw, wacc, lifetime)

    return total_overnight, total_annualized


def compute_system_fixed_costs(
    network: pypsa.Network,
    csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute all fixed / investment costs for the entire PyPSA network:
    - Generation & storage fixed costs per country and Europe-wide.
    - Interconnection fixed costs Europe-wide.

    Units:
        - Annualized CAPEX, FOM, Total Fixed Costs: M€/year
        - Overnight CAPEX: M€ (and convertible to B€)
    """
    tech_costs, interco_ref = load_fixed_costs_reference(csv_path=csv_path)
    country_capas = get_network_installed_capacities_per_country(network=network)
    interco_capas = get_network_interco_capacities(network=network)

    eur_to_m = 1e-6

    per_country_overnight_m: Dict[str, float] = {}
    per_country_ann_capex_m: Dict[str, float] = {}
    per_country_fom_m: Dict[str, float] = {}
    per_country_fixed_cost_m: Dict[str, float] = {}

    tot_gen_overnight_eur = 0.0
    tot_gen_ann_capex_eur = 0.0
    tot_gen_fom_eur = 0.0

    for country, caps in country_capas.items():
        c_res = compute_country_fixed_costs(capacities=caps, tech_costs=tech_costs)
        per_country_overnight_m[country] = round(c_res["overnight_eur"] * eur_to_m, 2)
        per_country_ann_capex_m[country] = round(c_res["annualized_capex_eur"] * eur_to_m, 2)
        per_country_fom_m[country] = round(c_res["fom_eur"] * eur_to_m, 2)
        per_country_fixed_cost_m[country] = round(c_res["total_fixed_cost_eur"] * eur_to_m, 2)

        tot_gen_overnight_eur += c_res["overnight_eur"]
        tot_gen_ann_capex_eur += c_res["annualized_capex_eur"]
        tot_gen_fom_eur += c_res["fom_eur"]

    # Interconnections
    tot_interco_mw = sum(interco_capas.values())
    tot_interco_ann_capex_eur = tot_interco_mw * interco_ref.get("annualized_capex", INTERCO_COSTS["annualized_capex"])
    tot_interco_fom_eur = tot_interco_mw * interco_ref.get("fom", INTERCO_COSTS["fom"])
    tot_interco_fixed_cost_eur = tot_interco_ann_capex_eur + tot_interco_fom_eur

    tot_generation_fixed_cost_m = round((tot_gen_ann_capex_eur + tot_gen_fom_eur) * eur_to_m, 2)
    tot_interco_fixed_cost_m = round(tot_interco_fixed_cost_eur * eur_to_m, 2)
    total_fixed_cost_m = round(tot_generation_fixed_cost_m + tot_interco_fixed_cost_m, 2)

    return {
        "per_country_overnight_capex": per_country_overnight_m,
        "per_country_annualized_capex": per_country_ann_capex_m,
        "per_country_fom_cost": per_country_fom_m,
        "per_country_fixed_cost": per_country_fixed_cost_m,
        "total_overnight_capex": round(tot_gen_overnight_eur * eur_to_m, 2),
        "total_annualized_capex": round(tot_gen_ann_capex_eur * eur_to_m, 2),
        "total_fom_cost": round(tot_gen_fom_eur * eur_to_m, 2),
        "total_generation_fixed_cost": tot_generation_fixed_cost_m,
        "total_interco_annualized_capex": round(tot_interco_ann_capex_eur * eur_to_m, 2),
        "total_interco_fom_cost": round(tot_interco_fom_eur * eur_to_m, 2),
        "total_interco_fixed_cost": tot_interco_fixed_cost_m,
        "total_fixed_cost": total_fixed_cost_m,
    }
