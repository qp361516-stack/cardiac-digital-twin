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
models/expected_dses/ Expected-DSES preprocessing artifacts
models/classifiers/   Classifier location (large classifier downloaded from Release)
models/reference/     Generated reference cache
models/ecg/           ECG evidence model metadata
models/legacy/        Small artifacts from the earlier model pipeline
data/reference/       Reference-workbook download instructions
data/benchmark/       Benchmark-workbook reference
docs/                 Documentation and source-document references
results/              Results-workbook reference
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

On first run, the application downloads the literature-conditioned reference workbook from the original public repository into `data/reference/` and creates a local cache under `models/reference/`. The large Expected-DSES Random Forest is retrieved from the original repository's `v1.0` GitHub Release. The final classifier is retrieved from the exact root-level model file used by the original application. Both are downloaded when they are not available locally. Internet access is therefore required on first run.

## Data and model provenance

The original repository, [turbo-broccoli](https://github.com/qp361516-stack/turbo-broccoli), is retained unchanged as the archival source for the original benchmark workbook, result workbook, research/code documents, per-disease model artifacts, and large Release assets.

- [Literature-conditioned reference workbook](https://github.com/qp361516-stack/turbo-broccoli/blob/main/Cardiac_Disease_Synchronized_Dataset_Patient_1_Literature_Conditioned_CLEAN.xlsx)
- [In-silico benchmark workbook](https://github.com/qp361516-stack/turbo-broccoli/blob/main/Cardiac_DSES_1000_FullMeanParameters_FIXED.xlsx)
- [Random Forest results workbook](https://github.com/qp361516-stack/turbo-broccoli/blob/main/RandomForest_DSES_Results%20(3).xlsx)
- [Colab setup guide](https://github.com/qp361516-stack/turbo-broccoli/blob/main/COLAB%20SET.docx)
- [Code walkthrough](https://github.com/qp361516-stack/turbo-broccoli/blob/main/code.docx)
- [Original v1.0 model Release](https://github.com/qp361516-stack/turbo-broccoli/releases/tag/v1.0)

Large binary datasets and model files are intentionally not duplicated in this repository; the running app retrieves the runtime-required files from the original public source. This keeps the clean repository manageable while preserving provenance.

## DSES calculation and model compatibility

The pathway-level DSES calculation is:

\[
\mathrm{DSES}_k = S_{\mathrm{entropy},k} \times S_{\mathrm{all},k}
\]

where \(S_{\mathrm{all},k}\) is the arithmetic mean of the metabolic, mechanical, thermodynamic, ATP, and entropy stress measures. The author-assigned Literature Scenario Factor has been removed from the reaction quotients, Gibbs-energy calculations, and DSES components. The reference builder no longer requires or reads the old workbook column.

Reaction reference medians, disease-level raw-DSES anchors, and the 1–100 disease signature values are recalculated using the revised formula. Old reference caches are rejected automatically.

The existing Expected-DSES Random Forest and 28-class classifier were trained using the previous DSES calculation. A temporary compatibility mode allows these older artifacts to run while retraining is postponed, but their outputs are **not recalibrated or validated** for the revised DSES features. Disease rankings and probabilities should therefore be treated as experimental, and the earlier 97.20% in-silico benchmark must not be presented as performance of this revised pipeline. The Streamlit app displays this limitation. When retraining is completed, save formula-version metadata (dses_formula_version: 2) with both model pipelines and evaluate the revised system on held-out data before reporting updated performance.

## Limitations

- Synthetic/in-silico scenario-recovery performance is not clinical diagnostic accuracy.
- Literature-conditioned data and simulator assumptions constrain what can be inferred.
- The ECG component predicts broad ECG superclasses and uses an explicit compatibility mapping; it is not a validated disease-level ECG diagnostic model.
- Independent evaluation on appropriately governed real-world clinical cohorts is required before clinical claims can be made.

## Provenance

This repository is an organized application-focused copy of [qp361516-stack/turbo-broccoli](https://github.com/qp361516-stack/turbo-broccoli). The original repository has not been modified.
