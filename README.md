# Cardiac Digital Twin

A computational research prototype combining a thermodynamics-informed cardiac Digital Twin, Disease-Specific Entropy Signatures (DSES), and machine-learning models for exploratory cardiac-condition analysis.

> **Research-use notice:** This software is an experimental computational research prototype. Its outputs are not medical diagnoses, treatment recommendations, or clinically validated probabilities. The reported benchmark is based on in-silico, literature-conditioned scenario families and does not establish clinical diagnostic accuracy.

## Project architecture

The application combines:
1. A deterministic patient-side cardiac Digital Twin.
2. Reaction-level and disease-level DSES calculations.
3. Conditional expected-DSES features.
4. A 28-class ExtraTrees classifier.
5. An independent ECG evidence module that predicts broad ECG superclasses; these superclasses are not equivalent to the application's individual disease labels.

The model assumes a resting patient and, in the current implementation, smoking is fixed to **NO**. Review the source code and research documentation before interpreting outputs.

## Repository layout

```text
cardiac-digital-twin/
├── src/                       # Application and computational modules
├── models/
│   ├── classifiers/           # Final 28-class classifier
│   ├── expected_dses/         # Expected-DSES model and preprocessing artifacts
│   ├── ecg/                   # ECG evidence model metadata
│   └── legacy_disease_rf/     # Per-disease models retained for provenance
├── data/
│   ├── reference/             # Literature-conditioned reaction workbook
│   └── benchmark/             # In-silico parameter benchmark workbook
├── docs/                      # Setup and code-reference documents
├── results/                   # Existing model result workbook
├── tests/                     # Regression checks
├── .devcontainer/
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run src/app.py
```

The reference workbook is stored at `data/reference/cardiac_disease_reference.xlsx`. The application and Digital Twin resolve this canonical location; reference caches are generated locally under `models/reference/` and are not committed.

## Model artifacts

The final 28-class classifier and its preprocessing artifacts are stored under `models/`. The expected-DSES Random Forest artifact (`disease_dses_rf.joblib`) is a large GitHub Release asset in the original `turbo-broccoli` repository and is downloaded at runtime by the application when it is not present locally. This external dependency is stated explicitly rather than represented as a file included in this repository.

The individual disease-specific Random Forest files are preserved in `models/legacy_disease_rf/` for provenance. They are not loaded by the current 28-class application path.

## Data and reproducibility

- `data/reference/` contains the literature-conditioned workbook used to build reference values.
- `data/benchmark/` contains the existing in-silico parameter benchmark workbook.
- `results/` retains the existing Random Forest result workbook.
- `docs/` contains the supplied setup and code-reference documents.

Generated caches, temporary downloads, Python bytecode, virtual environments, and local secrets are excluded from version control.

## Important limitations

- Synthetic or in-silico scenario-recovery performance is not clinical diagnostic accuracy.
- The literature-conditioned data and simulator assumptions constrain what can be inferred.
- The ECG component predicts broad PTB-XL-style superclasses and uses an explicit compatibility mapping; it should not be interpreted as a validated disease-level ECG diagnosis.
- Independent testing on appropriately governed real-world clinical cohorts is needed before any clinical claims can be made.

## Citation and attribution

This repository reorganizes and maintains the project files from [qp361516-stack/turbo-broccoli](https://github.com/qp361516-stack/turbo-broccoli). The source repository is retained unchanged as the archival copy.
