import inspect
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import digital_twin as dt


class LiteratureScenarioFactorRemovalTests(unittest.TestCase):
    def test_reaction_state_has_no_factor_argument(self):
        self.assertEqual(
            list(inspect.signature(dt.compute_reaction_state).parameters),
            ["common", "ph", "spo2", "fbs", "chol"],
        )

    def test_reference_builder_does_not_require_factor_column(self):
        rows_by_reaction = {reaction: [] for reaction in dt.REACTIONS}
        for disease, reactions in dt.DISEASE_REACTION_MAP.items():
            for reaction in reactions:
                rows_by_reaction[reaction].append({
                    "Heart Rate (HR)": 70.0,
                    "Systolic Blood Pressure (SBP)": 120.0,
                    "Diastolic Blood Pressure (DBP)": 80.0,
                    "End-Diastolic Volume (EDV)": 140.0,
                    "End-Systolic Volume (ESV)": 60.0,
                    "pH_a": 7.4,
                    "SpO2": 98.0,
                    "Fasting blood sugar (fbs)": 90.0,
                    "Serum cholesterol (chol)": 180.0,
                    "Associated Disease Condition": disease,
                })

        with tempfile.TemporaryDirectory() as folder:
            workbook = Path(folder) / "reference.xlsx"
            with pd.ExcelWriter(workbook) as writer:
                for reaction, rows in rows_by_reaction.items():
                    pd.DataFrame(rows).to_excel(
                        writer,
                        sheet_name=reaction,
                        index=False,
                    )

            refs = dt.build_training_references(str(workbook))
            self.assertEqual(refs["schema_version"], dt.REFERENCE_SCHEMA_VERSION)
            self.assertNotIn("factors", refs)
            self.assertEqual(
                set(refs["disease_signature_scalars"]),
                set(dt.DISEASE_REACTION_MAP),
            )

            patient = {
                "hr": 70.0, "sbp": 120.0, "dbp": 80.0,
                "edv": 140.0, "esv": 60.0, "ph": 7.4,
                "spo2": 98.0, "fbs": 90.0, "chol": 180.0,
            }
            result = dt.compute_patient_dses_scores(patient, refs)
            self.assertEqual(
                set(result["disease_table"]["Disease"]),
                set(dt.DISEASE_REACTION_MAP),
            )

            for disease, details in result["reaction_details"].items():
                for detail in details.values():
                    self.assertNotIn("Literature Scenario Factor", detail)
                    expected = detail["Entropy Stress"] * detail["All Stress Mean"]
                    self.assertAlmostEqual(
                        detail["Raw Reaction DSES"],
                        max(expected, dt.SOFT_FLOOR),
                        places=10,
                    )


if __name__ == "__main__":
    unittest.main()
