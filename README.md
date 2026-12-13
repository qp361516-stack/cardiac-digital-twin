# Cardiac Digital Twin

A computational research prototype combining a thermodynamics-informed cardiac Digital Twin, Disease-Specific Entropy Signatures (DSES), and machine-learning models for exploratory cardiac-condition analysis.

> **Research-use notice:** This software is an experimental computational research prototype. Its outputs are not medical diagnoses, treatment recommendations, or clinically validated probabilities. The reported benchmark is based on in-silico, literature-conditioned scenario families and does not establish clinical diagnostic accuracy.

## Architecture

- Deterministic patient-side cardiac Digital Twin.
- Reaction-level and disease-level DSES calculations.
- Conditional expected-DSES feature generation.
- 28-class ExtraTrees classifier.
- Separate ECG evidence module predicting broad ECG superclasses. These superclasses are not equivalent to the application's individual disease labels.

The current application assumes a resting patient; smoking is fixed to **NO**. Review the source code and limitations before interpreting outputs.

## Repository structure

```text
src/                  Application and scientific modules
models/expected_dses/ Expected-DSES model and preprocessing artifacts
models/classifiers/   Final 28-class classifier
models/reference/     Generated reference cache
models/ecg/           ECG evidence model metadata
models/legacy/        Small artifacts from the earlier model pipeline
data/reference/       Bundled literature-conditioned reference workbook
data/benchmark/       Bundled in-silico benchmark workbook
docs/                 Code walkthrough and setup guides
results/              Saved analysis workbook
tests/                Regression checks
```

## Setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

The reference workbook, benchmark workbook, Expected-DSES Random Forest, final 28-class classifier, and preprocessing files are included in this repository. The app reads these files from their local folders and creates a local reference cache under `models/reference/`. It does not download runtime data or models from `turbo-broccoli`. Internet access is only needed for installing Python packages (and for normal GitHub access when cloning the repository).

## Data and model provenance

The current application files are bundled in this repository so the main pipeline does not depend on downloading assets from another repository.

Included files:

- `data/reference/cardiac_disease_reference.xlsx` — literature-conditioned reference workbook.
- `data/benchmark/Cardiac_DSES_1000_FullMeanParameters_FIXED.xlsx` — in-silico benchmark workbook.
- `models/expected_dses/disease_dses_rf.joblib` — Expected-DSES Random Forest.
- `models/expected_dses/disease_dses_model_columns.joblib` and `disease_dses_model_medians.joblib` — preprocessing artifacts.
- `models/classifiers/cardiac_dses_28class_classifier.joblib` — final 28-class classifier.
- `results/random_forest_dses_results.xlsx` — saved Random Forest results.
- `docs/code_walkthrough.docx` and `docs/colab_setup_guide.docx` — project documentation.

The files were sourced from the earlier [turbo-broccoli repository](https://github.com/qp361516-stack/turbo-broccoli) and copied into this repository. That repository remains an archival record of earlier code and additional legacy artifacts; it is not a runtime dependency of the current application. Older per-disease Random Forest files and previous application scripts are not copied because the current 28-class pipeline does not load them.

## DSES calculation and model compatibility

The pathway-level DSES calculation is:

\[
\mathrm{DSES}_k = S_{\mathrm{entropy},k} \times S_{\mathrm{all},k}
\]

where \(S_{\mathrm{all},k}\) is the arithmetic mean of the metabolic, mechanical, thermodynamic, ATP, and entropy stress measures. The author-assigned Literature Scenario Factor has been removed from the reaction quotients, Gibbs-energy calculations, and DSES components. The reference builder no longer requires or reads the old workbook column.

Reaction reference medians, disease-level raw-DSES anchors, and the 1–100 disease signature values are recalculated using the revised formula. Old reference caches are rejected automatically.

The existing Expected-DSES Random Forest and 28-class classifier were trained using the previous DSES calculation. The current code can load these artifacts, but their outputs are **not recalibrated or validated** for the revised DSES features. Disease rankings and probabilities should therefore be treated as experimental, and the earlier 97.20% in-silico benchmark must not be presented as performance of this revised pipeline. The classifier module checks formula-version metadata and emits a compatibility warning when the metadata is missing or does not match. When retraining is completed, save formula-version metadata (dses_formula_version: 2) with both model pipelines and evaluate the revised system on held-out data before reporting updated performance.

## Limitations

- Synthetic/in-silico scenario-recovery performance is not clinical diagnostic accuracy.
- Literature-conditioned data and simulator assumptions constrain what can be inferred.
- The ECG component predicts broad ECG superclasses and uses an explicit compatibility mapping; it is not a validated disease-level ECG diagnostic model.
- Independent evaluation on appropriately governed real-world clinical cohorts is required before clinical claims can be made.

## Provenance

This repository is an organized application-focused copy of [qp361516-stack/turbo-broccoli](https://github.com/qp361516-stack/turbo-broccoli). The original repository has not been modified.
