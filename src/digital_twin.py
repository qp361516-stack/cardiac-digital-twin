# Cardiac DSES calculations and disease-specific patient signatures.
# Inputs represent a resting, non-smoking patient.
import math
import numpy as np
from typing import Dict, Any

import os
import re
import pickle
import urllib.request
import pandas as pd
from pathlib import Path
SOFT_FLOOR = 1e-6
DG_FLOOR = 1.0

RPP_REF = 10000.0
LVSW_REF = 0.9
MVO2_REST = 8.0
MYOCARDIAL_MASS = 300.0
O2_ENERGY = 20.2

ATP_ENERGY = 30500.0
ATP_COUPLING_EFFICIENCY = 0.60
R_GAS = 8.314
TEMPERATURE_K = 310.15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_WORKBOOK = PROJECT_ROOT / "data" / "reference" / "cardiac_disease_reference.xlsx"
REFERENCE_CACHE = PROJECT_ROOT / "models" / "reference" / "digital_twin_reference_cache.pkl"
REFERENCE_CACHE.parent.mkdir(parents=True, exist_ok=True)

REACTIONS = [
    "Metabolism",
    "ATP Utilization",
    "Ion Transport",
    "Calcium Handling",
    "Redox Metabolism",
    "Nitric Oxide Metabolism",
]

# Disease-to-reaction mapping

DISEASE_REACTION_MAP = {
    "Ischemic heart disease": ["Metabolism"],
    "Heart failure": [
        "Metabolism",
        "ATP Utilization",
        "Calcium Handling",
        "Redox Metabolism",
        "Nitric Oxide Metabolism",
    ],
    "Diabetic cardiomyopathy": ["Metabolism", "Redox Metabolism"],
    "Obesity-related cardiomyopathy": ["Metabolism"],
    "Metabolic cardiomyopathy": ["Metabolism"],
    "Mitochondrial cardiomyopathies": ["Metabolism"],
    "Ischemia": ["ATP Utilization"],
    "Myocardial infarction": ["ATP Utilization", "Redox Metabolism"],
    "Hypertrophic cardiomyopathy": ["ATP Utilization", "Calcium Handling"],
    "Mitochondrial diseases": ["ATP Utilization"],
    "ATP-sensitive potassium channel disorders": ["ATP Utilization"],
    "Cardiac arrhythmias": ["Ion Transport"],
    "Long QT syndrome": ["Ion Transport"],
    "Brugada syndrome": ["Ion Transport"],
    "Short QT syndrome": ["Ion Transport"],
    "Atrial fibrillation": ["Ion Transport"],
    "Heart block": ["Ion Transport"],
    "Sudden cardiac death": ["Ion Transport"],
    "Dilated cardiomyopathy": ["Calcium Handling"],
    "Arrhythmias": ["Calcium Handling"],
    "CPVT": ["Calcium Handling"],
    "Ischemia-reperfusion injury": ["Redox Metabolism"],
    "Atherosclerosis": ["Redox Metabolism", "Nitric Oxide Metabolism"],
    "Oxidative-stress cardiomyopathy": ["Redox Metabolism"],
    "Hypertension": ["Nitric Oxide Metabolism"],
    "Coronary artery disease": ["Nitric Oxide Metabolism"],
    "Endothelial dysfunction": ["Nitric Oxide Metabolism"],
    "Pulmonary hypertension": ["Nitric Oxide Metabolism"],
}

DSES_FORMULA_VERSION = 2
REFERENCE_SCHEMA_VERSION = 2

# Numerical helpers

def finite_positive(x, floor=SOFT_FLOOR):
    x = float(x)
    if not np.isfinite(x):
        return float(floor)
    return max(x, float(floor))

def safe_ratio(a, b, floor=SOFT_FLOOR):
    return float(a) / finite_positive(b, floor)

def safe_log_q(q):
    return math.log(finite_positive(q, 1e-12))

# Shared cardiac calculations

def compute_common_layer(
    hr,
    sbp,
    dbp,
    edv,
    esv,
):
    if edv <= esv:
        raise ValueError("EDV must be greater than ESV.")
    if sbp <= dbp:
        raise ValueError("SBP must be greater than DBP.")

    sv = edv - esv
    ef = sv / edv
    map_pressure = dbp + (sbp - dbp) / 3.0
    co = sv * hr
    rpp = hr * sbp
    lvsw = sv * map_pressure * 0.000133322

    rpp_component = safe_ratio(rpp, RPP_REF)
    lvsw_component = safe_ratio(lvsw, LVSW_REF)
    metabolic_demand = (
        0.7 * rpp_component
        + 0.3 * lvsw_component
    )

    mvo2 = MVO2_REST * metabolic_demand
    mvo2_total = mvo2 * MYOCARDIAL_MASS / 100.0
    chemical_power = mvo2_total * O2_ENERGY / 60.0
    mechanical_power = lvsw * hr / 60.0
    heat_production = max(
        chemical_power - mechanical_power,
        0.0,
    )

    atp_energy_production = (
        chemical_power
        * 60.0
        * ATP_COUPLING_EFFICIENCY
    )
    atp_production = (
        atp_energy_production
        / ATP_ENERGY
    )
    mechanical_energy = mechanical_power * 60.0
    atp_utilization = mechanical_energy / ATP_ENERGY

    atp_fraction = safe_ratio(
        atp_utilization,
        atp_production,
    )
    atp_balance = atp_production - atp_utilization

    return {
        "SV": sv,
        "EF": ef,
        "MAP": map_pressure,
        "CO": co,
        "RPP": rpp,
        "LVSW": lvsw,
        "RPP_component": rpp_component,
        "LVSW_component": lvsw_component,
        "Metabolic Demand Index": metabolic_demand,
        "MVO2": mvo2,
        "MVO2_total": mvo2_total,
        "O2 Consumption (mL/min)": mvo2_total,
        "Chemical Power (W)": chemical_power,
        "Mechanical Power (W)": mechanical_power,
        "Heat Production (W)": heat_production,
        "ATP Energy Production (J/min)": atp_energy_production,
        "ATP Production (mol/min)": atp_production,
        "Mechanical Energy Demand (J/min)": mechanical_energy,
        "ATP Utilization (mol/min)": atp_utilization,
        "ATP Utilization Fraction": atp_fraction,
        "ATP Balance (mol/min)": atp_balance,
    }

# Reaction thermodynamics

def compute_reaction_state(common, ph, spo2, fbs, chol):
    atp_fraction = common["ATP Utilization Fraction"]
    atp_utilization = common["ATP Utilization (mol/min)"]
    atp_production = common["ATP Production (mol/min)"]
    atp_balance = common["ATP Balance (mol/min)"]
    chemical_power = common["Chemical Power (W)"]
    mechanical_energy = common["Mechanical Energy Demand (J/min)"]

    reaction_energy = {
        "Metabolism": chemical_power * 60.0,
        "ATP Utilization": mechanical_energy,
        "Ion Transport": mechanical_energy * atp_fraction,
        "Calcium Handling": mechanical_energy * atp_fraction,
        "Redox Metabolism": chemical_power * 60.0 * atp_fraction,
        "Nitric Oxide Metabolism": chemical_power * 60.0 * atp_fraction,
    }

    calcium_hr_reference = common.get(
        "Calcium HR Reference",
        common["HR"],
    )
    q = {
        "Metabolism": (
            ((fbs + 1.0) * chol)
            / (spo2 * finite_positive(atp_balance))
        ),
        "ATP Utilization": safe_ratio(atp_utilization, atp_production),
        "Ion Transport": atp_fraction * (10.0 ** (7.4 - ph)),
        "Calcium Handling": (
            atp_fraction
            * ph
            * common["HR"]
            / finite_positive(calcium_hr_reference)
        ),
        "Redox Metabolism": atp_fraction * (spo2 / 100.0),
        "Nitric Oxide Metabolism": atp_fraction * (ph * spo2 / 100.0),
    }

    dg0 = {
        "Metabolism": -2870000.0,
        "ATP Utilization": -30500.0,
        "Ion Transport": -50000.0,
        "Calcium Handling": -50000.0,
        "Redox Metabolism": -220000.0,
        "Nitric Oxide Metabolism": -100000.0,
    }
    dg = {
        reaction: dg0[reaction] + R_GAS * TEMPERATURE_K * safe_log_q(q[reaction])
        for reaction in REACTIONS
    }
    reaction_entropy_flow = {
        reaction: max(
            abs(dg[reaction])
            * reaction_energy[reaction]
            / max(abs(dg[reaction]), DG_FLOOR)
            / TEMPERATURE_K,
            SOFT_FLOOR,
        )
        for reaction in REACTIONS
    }

    return {
        "Q": q,
        "dG": dg,
        "Energy Demand (J/min)": reaction_energy,
        "Entropy Flow (J/K/min)": reaction_entropy_flow,
    }

def scale_disease_signatures(raw_medians):
    valid = {
        disease: float(value)
        for disease, value in raw_medians.items()
        if np.isfinite(value)
    }
    if not valid:
        return {}

    low = min(valid.values())
    span = max(valid.values()) - low
    if span <= SOFT_FLOOR:
        return {disease: 50.5 for disease in valid}

    return {
        disease: float(np.clip(1.0 + (value - low) * 99.0 / span, 1.0, 100.0))
        for disease, value in valid.items()
    }


# Build reference values from the workbook

def build_training_references(workbook_path):
    """Build reaction reference medians and disease-specific raw-DSES medians
    from the literature-conditioned workbook used by the model.
    """
    if not os.path.exists(workbook_path):
        raise FileNotFoundError(
            f"Reference workbook not found: {workbook_path}"
        )

    reaction_rows = {r: [] for r in REACTIONS}
    disease_reaction_medians = {
        disease: {} for disease in DISEASE_REACTION_MAP
    }

    xls = pd.ExcelFile(workbook_path)

    required = [
        "Heart Rate (HR)",
        "Systolic Blood Pressure (SBP)",
        "Diastolic Blood Pressure (DBP)",
        "End-Diastolic Volume (EDV)",
        "End-Systolic Volume (ESV)",
        "pH_a",
        "SpO2",
        "Fasting blood sugar (fbs)",
        "Serum cholesterol (chol)",
        "Associated Disease Condition",
    ]

    # Calculate reaction-specific values from each workbook sheet.
    for reaction in REACTIONS:
        if reaction not in xls.sheet_names:
            continue

        df = pd.read_excel(workbook_path, sheet_name=reaction)

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"{reaction}: missing columns {missing}"
            )

        for col in required[:-1]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        hr = df["Heart Rate (HR)"]
        sbp = df["Systolic Blood Pressure (SBP)"]
        dbp = df["Diastolic Blood Pressure (DBP)"]
        edv = df["End-Diastolic Volume (EDV)"]
        esv = df["End-Systolic Volume (ESV)"]
        ph = df["pH_a"]
        spo2 = df["SpO2"]
        fbs = df["Fasting blood sugar (fbs)"]
        chol = df["Serum cholesterol (chol)"]

        sv = edv - esv
        map_pressure = dbp + (sbp - dbp) / 3.0
        rpp = hr * sbp
        lvsw = sv * map_pressure * 0.000133322

        mdi = (
            0.7 * (rpp / RPP_REF)
            + 0.3 * (lvsw / LVSW_REF)
        )
        mvo2 = MVO2_REST * mdi
        mvo2_total = mvo2 * MYOCARDIAL_MASS / 100.0
        chemical_power = mvo2_total * O2_ENERGY / 60.0
        mechanical_power = lvsw * hr / 60.0
        mechanical_energy = mechanical_power * 60.0

        atp_production = (
            chemical_power
            * 60.0
            * ATP_COUPLING_EFFICIENCY
            / ATP_ENERGY
        )
        atp_utilization = mechanical_energy / ATP_ENERGY
        atp_fraction = (
            atp_utilization
            / np.maximum(atp_production, SOFT_FLOOR)
        )
        atp_balance = (
            atp_production - atp_utilization
        )

        if reaction == "Metabolism":
            q = (
                ((fbs + 1.0) * chol)
                / (
                    spo2
                    * np.maximum(atp_balance, SOFT_FLOOR)
                )
            )
            dg = -2870000.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = chemical_power * 60.0

        elif reaction == "ATP Utilization":
            q = (
                atp_utilization
                / np.maximum(atp_production, SOFT_FLOOR)
            )
            dg = -30500.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = mechanical_energy

        elif reaction == "Ion Transport":
            q = (
                atp_fraction
                * (10.0 ** (7.4 - ph))
            )
            dg = -50000.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = mechanical_energy * atp_fraction

        elif reaction == "Calcium Handling":
            # Calcium Handling uses the mean heart rate from its workbook sheet.
            mean_hr = float(hr.mean())
            calcium_hr_ratio = (
                ph
                * hr
                / max(mean_hr, SOFT_FLOOR)
            )
            q = (
                atp_fraction
                * calcium_hr_ratio
            )
            dg = -50000.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = mechanical_energy * atp_fraction

        elif reaction == "Redox Metabolism":
            q = (
                atp_fraction
                * (spo2 / 100.0)
            )
            dg = -220000.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = (
                chemical_power
                * 60.0
                * atp_fraction
            )

        else:
            q = (
                atp_fraction
                * (ph * spo2 / 100.0)
            )
            dg = -100000.0 + R_GAS * TEMPERATURE_K * np.log(
                np.maximum(q, 1e-12)
            )
            energy = (
                chemical_power
                * 60.0
                * atp_fraction
            )

        entropy = np.maximum(
            np.abs(dg)
            * energy
            / np.maximum(np.abs(dg), DG_FLOOR)
            / TEMPERATURE_K,
            SOFT_FLOOR,
        )

        reaction_rows[reaction].append(
            pd.DataFrame(
                {
                    "mvo2": mvo2,
                    "mechanical_power": mechanical_power,
                    "dg_abs": np.abs(dg),
                    "atp_fraction": atp_fraction,
                    "entropy_flow": entropy,
                    "disease": (
                        df["Associated Disease Condition"]
                        .astype(str)
                        .str.strip()
                    ),
                }
            )
        )

    reaction_refs = {}

    # Calculate the reference medians for each reaction.
    for reaction in REACTIONS:
        if not reaction_rows[reaction]:
            raise ValueError(
                f"No reference rows found for reaction: {reaction}"
            )

        d = pd.concat(
            reaction_rows[reaction],
            ignore_index=True,
        )

        # Keep the original Calcium Handling convention: normalize heart rate
        # by the mean heart rate recorded in that reaction sheet.
        try:
            source_df = pd.read_excel(
                workbook_path,
                sheet_name=reaction,
                usecols=["Heart Rate (HR)"],
            )
            source_hr = pd.to_numeric(
                source_df["Heart Rate (HR)"],
                errors="coerce",
            ).dropna()
            d.attrs["mean_hr"] = (
                float(source_hr.mean())
                if len(source_hr)
                else 75.0
            )
        except Exception:
            d.attrs["mean_hr"] = 75.0

        reaction_refs[reaction] = {
            "mvo2_median": float(d["mvo2"].median()),
            "mechanical_power_median": float(
                d["mechanical_power"].median()
            ),
            "dg_abs_median": float(
                d["dg_abs"].median()
            ),
            "atp_fraction_median": float(
                d["atp_fraction"].median()
            ),
            "entropy_flow_median": float(
                d["entropy_flow"].median()
            ),
            "calcium_hr_reference": float(
                d.attrs.get("mean_hr", 75.0)
            ),
        }

        # Calculate the reaction-level DSES components.
        d["metabolic_stress"] = (
            d["mvo2"]
            / finite_positive(
                reaction_refs[reaction]["mvo2_median"]
            )
        )
        d["mechanical_stress"] = (
            d["mechanical_power"]
            / finite_positive(
                reaction_refs[reaction][
                    "mechanical_power_median"
                ]
            )
        )
        d["thermodynamic_stress"] = (
            d["dg_abs"]
            / finite_positive(
                reaction_refs[reaction]["dg_abs_median"]
            )
        )
        d["atp_stress"] = (
            d["atp_fraction"]
            / finite_positive(
                reaction_refs[reaction][
                    "atp_fraction_median"
                ]
            )
        )
        d["entropy_stress"] = (
            d["entropy_flow"]
            / finite_positive(
                reaction_refs[reaction][
                    "entropy_flow_median"
                ]
            )
        )
        d["all_stress_mean"] = d[
            [
                "metabolic_stress",
                "mechanical_stress",
                "thermodynamic_stress",
                "atp_stress",
                "entropy_stress",
            ]
        ].mean(axis=1)
        d["entropy_ratio"] = d[
            "entropy_stress"
        ]
        d["component"] = (
            d["entropy_ratio"]
            * d["all_stress_mean"]
        )

        # Save reference anchors only for disease–reaction pairs
        # included in the mapping.
        for disease in DISEASE_REACTION_MAP:
            if reaction not in DISEASE_REACTION_MAP[disease]:
                continue

            mask = (
                d["disease"].map(normalize_disease_name)
                == normalize_disease_name(disease)
            )
            vals = pd.to_numeric(
                d.loc[mask, "component"],
                errors="coerce",
            ).dropna()

            if len(vals):
                disease_reaction_medians[disease][reaction] = float(
                    vals.median()
                )

    # Calculate disease-level raw-DSES anchors from mapped reactions.
    disease_raw_medians = {}

    for disease, reaction_map in DISEASE_REACTION_MAP.items():
        values = [
            disease_reaction_medians[disease][reaction]
            for reaction in reaction_map
            if reaction in disease_reaction_medians[disease]
        ]

        if values:
            disease_raw_medians[disease] = float(
                np.mean(values)
            )

    result = {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "temperature_K": TEMPERATURE_K,
        "reaction_references": reaction_refs,
        "disease_raw_medians": disease_raw_medians,
        "disease_signature_scalars": scale_disease_signatures(
            disease_raw_medians
        ),
        "mapping": DISEASE_REACTION_MAP,
    }

    return result

def load_reference_bundle():
    if os.path.exists(REFERENCE_CACHE):
        try:
            with open(REFERENCE_CACHE, "rb") as fh:
                bundle = pickle.load(fh)
            if (
                isinstance(bundle, dict)
                and bundle.get("schema_version") == REFERENCE_SCHEMA_VERSION
            ):
                return bundle
        except Exception:
            pass
        try:
            Path(REFERENCE_CACHE).unlink()
        except OSError:
            pass

    bundle = build_training_references(REFERENCE_WORKBOOK)
    with open(REFERENCE_CACHE, "wb") as fh:
        pickle.dump(bundle, fh)
    return bundle

# Normalize disease names

def normalize_disease_name(name):
    s = str(name).strip().lower()
    s = s.replace(
        "catecholaminergic polymorphic ventricular tachycardia (cpvt)",
        "cpvt",
    )
    s = s.replace("catecholaminergic polymorphic ventricular tachycardia", "cpvt")
    return re.sub(r"\s+", " ", s)

# Calculate patient DSES values

def compute_patient_dses(
    hr,
    sbp,
    dbp,
    edv,
    esv,
    ph,
    spo2,
    fbs,
    chol,
    reference_bundle,
):
    # Calculate shared cardiac measurements once.
    common = compute_common_layer(
        hr=hr,
        sbp=sbp,
        dbp=dbp,
        edv=edv,
        esv=esv,
    )
    common["HR"] = hr

    refs = reference_bundle[
        "reaction_references"
    ]

    common["Calcium HR Reference"] = refs[
        "Calcium Handling"
    ].get("calcium_hr_reference", common["HR"])

    disease_raw_medians = reference_bundle[
        "disease_raw_medians"
    ]

    signatures = reference_bundle[
        "disease_signature_scalars"
    ]

    reaction_state = compute_reaction_state(
        common,
        ph,
        spo2,
        fbs,
        chol,
    )
    reaction_output = {}

    def reaction_component(reaction):
        dg = reaction_state["dG"][reaction]
        entropy = reaction_state["Entropy Flow (J/K/min)"][reaction]

        ref = refs[reaction]

        metabolic_stress = safe_ratio(
            common["MVO2"],
            ref["mvo2_median"],
        )
        mechanical_stress = safe_ratio(
            common["Mechanical Power (W)"],
            ref["mechanical_power_median"],
        )
        thermodynamic_stress = safe_ratio(
            abs(dg),
            ref["dg_abs_median"],
        )
        atp_stress = safe_ratio(
            common["ATP Utilization Fraction"],
            ref["atp_fraction_median"],
        )
        entropy_stress = safe_ratio(
            entropy,
            ref["entropy_flow_median"],
        )

        all_stress_mean = (
            metabolic_stress
            + mechanical_stress
            + thermodynamic_stress
            + atp_stress
            + entropy_stress
        ) / 5.0

        component = entropy_stress * all_stress_mean

        return {
            "Q": reaction_state["Q"][reaction],
            "dG (J/mol)": dg,
            "Entropy Flow (J/K/min)": entropy,
            "Metabolic Stress": metabolic_stress,
            "Mechanical Stress": mechanical_stress,
            "Thermodynamic Stress": thermodynamic_stress,
            "ATP Stress": atp_stress,
            "Entropy Stress": entropy_stress,
            "All Stress Mean": all_stress_mean,
            "Raw Reaction DSES": max(
                component,
                SOFT_FLOOR,
            ),
        }

    # Build the patient signature for each mapped disease.
    disease_rows = []

    for disease, reactions in DISEASE_REACTION_MAP.items():
        reaction_values = []
        per_reaction = {}

        for reaction in reactions:
            detail = reaction_component(reaction)
            per_reaction[reaction] = detail
            reaction_values.append(
                detail["Raw Reaction DSES"]
            )

        raw_dses = (
            float(np.mean(reaction_values))
            if reaction_values
            else SOFT_FLOOR
        )

        training_anchor = disease_raw_medians.get(
            disease,
            np.nan,
        )

        signature = signatures.get(
            disease,
            np.nan,
        )

        if (
            np.isfinite(training_anchor)
            and training_anchor > SOFT_FLOOR
            and np.isfinite(signature)
        ):
            # Scale the patient's raw DSES by its training anchor, then apply
            # the disease-specific signature.
            calibrated = (
                signature
                * (
                    raw_dses
                    / training_anchor
                )
            )
        else:
            calibrated = raw_dses

        calibrated = float(
            np.clip(
                calibrated,
                1.0,
                100.0,
            )
        )

        disease_rows.append(
            {
                "Disease": disease,
                "Mapped Reactions": ", ".join(reactions),
                "Raw DSES": raw_dses,
                "Training Raw Anchor": training_anchor,
                "Disease Signature": signature,
                "Patient DSES (1-100)": calibrated,
            }
        )

        reaction_output[disease] = per_reaction

    disease_table = (
        pd.DataFrame(disease_rows)
        .sort_values(
            "Patient DSES (1-100)",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    # Calculate the full-system entropy diagnostic using the
    # Digital Twin's energy and Gibbs balance.
    reaction0 = reaction_state

    dn_metabolism = (
        common["Chemical Power (W)"] * 60.0
        / max(
            abs(reaction0["dG"]["Metabolism"]),
            DG_FLOOR,
        )
    )
    dn_atp = common[
        "ATP Utilization (mol/min)"
    ]
    dn_ion = (
        common["Mechanical Power (W)"] * 60.0
        * common["ATP Utilization Fraction"]
        / max(
            abs(reaction0["dG"]["Ion Transport"]),
            DG_FLOOR,
        )
    )
    dn_calcium = (
        common["Mechanical Power (W)"] * 60.0
        * common["ATP Utilization Fraction"]
        / max(
            abs(reaction0["dG"]["Calcium Handling"]),
            DG_FLOOR,
        )
    )
    dn_redox = (
        common["Chemical Power (W)"] * 60.0
        * common["ATP Utilization Fraction"]
        / max(
            abs(reaction0["dG"]["Redox Metabolism"]),
            DG_FLOOR,
        )
    )
    dn_no = (
        common["Chemical Power (W)"] * 60.0
        * common["ATP Utilization Fraction"]
        / max(
            abs(reaction0["dG"]["Nitric Oxide Metabolism"]),
            DG_FLOOR,
        )
    )

    gibbs_sum = (
        reaction0["dG"]["Metabolism"]
        * dn_metabolism
        + reaction0["dG"]["ATP Utilization"]
        * dn_atp
        + reaction0["dG"]["Ion Transport"]
        * dn_ion
        + reaction0["dG"]["Calcium Handling"]
        * dn_calcium
        + reaction0["dG"]["Redox Metabolism"]
        * dn_redox
        + reaction0["dG"]["Nitric Oxide Metabolism"]
        * dn_no
    )

    entropy_flow_full = (
        common["Chemical Power (W)"] * 60.0
        + common["Mechanical Power (W)"] * 60.0
        - gibbs_sum
    ) / TEMPERATURE_K

    # Prepare the reaction summary shown in the app.
    top_disease = disease_table.iloc[0].to_dict()

    result = {
        "common": common,
        "reaction_details": reaction_output,
        "disease_table": disease_table,
        "full_entropy_flow": float(
            max(entropy_flow_full, SOFT_FLOOR)
        ),
        "top_disease": top_disease,
    }

    return result

DEFAULT_REFERENCE_WORKBOOK = PROJECT_ROOT / "data" / "reference" / "cardiac_disease_reference.xlsx"
DEFAULT_CACHE = PROJECT_ROOT / "models" / "reference" / "digital_twin_reference_cache.pkl"

def build_or_load_references(workbook_path=None, cache_path=None):
    workbook_path = str(workbook_path or DEFAULT_REFERENCE_WORKBOOK)
    cache_path = str(cache_path or DEFAULT_CACHE)
    Path(workbook_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    if not Path(workbook_path).exists():
        source_url = "https://raw.githubusercontent.com/qp361516-stack/turbo-broccoli/main/Cardiac_Disease_Synchronized_Dataset_Patient_1_Literature_Conditioned_CLEAN.xlsx"
        try:
            urllib.request.urlretrieve(source_url, workbook_path)
        except Exception as exc:
            raise FileNotFoundError(f"Could not download the required literature-conditioned reference workbook from {source_url}: {exc}") from exc

    required_keys = {
        "schema_version",
        "reaction_references",
        "disease_raw_medians",
        "disease_signature_scalars",
        "mapping",
    }

    # Reuse a cache only when it contains the current reference format.
    if Path(cache_path).exists():
        try:
            with open(cache_path, "rb") as f:
                bundle = pickle.load(f)

            if (
                isinstance(bundle, dict)
                and required_keys.issubset(bundle.keys())
                and bundle.get("schema_version") == REFERENCE_SCHEMA_VERSION
            ):
                return bundle

            # Rebuild the cache when it is outdated or cannot be read.
            try:
                Path(cache_path).unlink()
            except OSError:
                pass

        except Exception:
            try:
                Path(cache_path).unlink()
            except OSError:
                pass

    bundle = build_training_references(workbook_path)

    if (
        not isinstance(bundle, dict)
        or not required_keys.issubset(bundle.keys())
        or bundle.get("schema_version") != REFERENCE_SCHEMA_VERSION
    ):
        raise ValueError(
            "Reference builder returned an incomplete bundle. "
            "Expected keys: "
            + ", ".join(sorted(required_keys))
        )

    with open(cache_path, "wb") as f:
        pickle.dump(bundle, f)

    return bundle

def compute_patient_state(**patient):
    return compute_common_layer(
        hr=patient["hr"], sbp=patient["sbp"], dbp=patient["dbp"],
        edv=patient["edv"], esv=patient["esv"]
    )

def compute_patient_dses_scores(patient, reference_bundle):
    return compute_patient_dses(
        hr=patient["hr"], sbp=patient["sbp"], dbp=patient["dbp"],
        edv=patient["edv"], esv=patient["esv"], ph=patient["ph"],
        spo2=patient["spo2"], fbs=patient["fbs"], chol=patient["chol"],
        reference_bundle=reference_bundle
    )
