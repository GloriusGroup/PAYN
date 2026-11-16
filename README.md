# PAYN: Positivity is All You Need 

<div align="center">
  <img src="docs/spy_logo.png" alt="PAYN Logo" width="600"/>
  <br>
<em><b>Data augmentation of negative data of organic reactions<br>for improved machine learning yield predictions.</b></em></div>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://img.shields.io/badge/docs-v1.0.0-blue.svg)](https://GloriusGroup.github.io/PAYN/)
[![Testing](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)
[![Code Style: Google](https://img.shields.io/badge/code%20style-google-blueviolet.svg)](https://github.com/google/styleguide/blob/gh-pages/pyguide.md)
[![Preprint](https://img.shields.io/badge/ChemRxiv-Preprint-b31b1b.svg)](https://doi.org/10.26434/chemrxiv-2025-hq4rx)

</div>

<p align="center">
  <a href="#description">Description</a> •
  <a href="#key-features">Key Features</a> •
  <a href="#documentation">Documentation</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#module-architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

---

## Description

**PAYN** (Positivity Is All You Need) is an open-source Python framework designed to address the "missing negative data" problem in organic reaction datasets (e.g., Reaxys, SciFinder, reaction scopes). Due to publication bias, literature datasets are heavily skewed towards successful reactions, severely limiting the generalization capability of Machine Learning models.

PAYN leverages **Positive-Unlabeled (PU) Learning** and the **Spy Technique** to recover "Reliable Negatives" from unlabeled data spaces. By statistically identifying failed reactions hidden within sparse datasets, PAYN constructs balanced, high-quality training sets that significantly improve yield prediction accuracy.

## Key Features

* **Spy-Based PU Learning:** Implements controlled-ratio splitting and dynamic thresholding to identify reliable negatives with high precision.
* **Featurization:** Supports **ECFP**, our proprietary Multi-Feature Fingerprinting (**MFF**) with automated bit condensation and custom, pregenerated features.
* **Reproducible Configuration:** "Config-as-Code" architecture using hierarchical YAML/JSON files and strict schema validation.
* **Automated Optimization:** Integrated Bayesian Optimization (via Optuna) for both CatBoost classifiers (Spy Model) and regressors (Yield Prediction Model).
* **Scientific Logging:** Centralized MLflow integration for artifact serialization, hyperparameter tracking, and reproducibility snapshots.
* **HPC Ready:** Automatic detection of SLURM environments for optimized thread allocation.

## Documentation
Full documentation, including API references, is available online at [**https://GloriusGroup.github.io/PAYN/**](https://GloriusGroup.github.io/PAYN/).



## Installation

PAYN requires **Python 3.12**. We assume the use of [Poetry](https://python-poetry.org/) for strict dependency management and reproducibility.

### Poetry (Recommended)

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/GloriusGroup/PAYN.git
    cd PAYN
    ```

2.  **Install dependencies:**
    ```bash
    poetry install
    ```

3.  **Activate the environment:**
    ```bash
    poetry shell
    ```

## Quick Start

The core workflow is orchestrated by `run_spy.py`. You can trigger a run using a configuration file, and optionally override parameters via the CLI (useful for SLURM job arrays or quick experiments).

**1. Prepare your config:**
Ensure you have a `config.yaml` defined in the root directory.

**2. Run the pipeline:**

```bash
# Run with default config
poetry run python run_spy.py

# Run with CLI overrides (e.g., changing the spy tolerance)
poetry run python run_spy.py --spy_splitting_spy_tolerance 0.10
```

**3. View Results:**
Check the mlruns/ directory or launch the MLflow UI to visualize metrics:

```bash
poetry run mlflow ui
```


## Module Architecture

The repository is structured into modular components to enforce a strict separation of concerns, ensuring reproducibility and extensibility:

| Module | Description |
| :--- | :--- |
| **`payn.ConfigLoader`** | Manages hierarchical configuration (YAML/JSON) and generates dynamic CLI arguments for SLURM integration. |
| **`payn.Logging`** | Centralizes experimental tracking via MLflow, enforcing artifact serialization and parameter provenance. |
| **`payn.DataSchema`** | Enforces runtime schema validation and mathematically verifies index disjointness to prevent data leakage. |
| **`payn.Featurisation`** | Orchestrates SMILES-to-Fingerprint transformation, supporting ECFP, Multi-Feature Fingerprinting (MFF) and custom precalculated features. |
| **`payn.Splitting`** | Reproducibly partitions and cross validates data using Random, Scaffold, or Butina clustering strategies. |
| **`payn.SpySplitting`** | Transforms fully labeled data into PU data and injects known positives ("Spies") into Unlabeled set. |
| **`payn.AugmentationModels`** | Contains the `SpyModel` for PU classification and the engine for identifying **Reliable Negatives** via dynamic thresholding. |
| **`payn.Optimization`** | Performs hyperparameter tuning (Bayesian TPE or Grid Search) with deterministic state handling for reproducibility. |
| **`payn.Recombination`** | Constructs balanced datasets for downstream tasks by merging verified positives with identified reliable negatives. |
| **`payn.RegModel`** | Wraps `CatBoostRegressor` for the final yield prediction task, handling categorical features and parallel execution. |
| **`payn.Evaluator`** | Computes specialized PU metrics (Negative Precision/Recall) to assess the purity of the identified negative set. |
| **`payn.Visualisation`** | Generates diagnostic plots for data distributions, hyperparameter importance, and optimization history. |

## Testing & Validation

PAYN includes a comprehensive test suite of **>130 tests** focusing on reproducibility and determinism.

* **Determinism:** All stochastic processes (splitting, featurization) are verified to be bit-for-bit reproducible given a fixed seed.
* **Logic Isolation:** External heavy dependencies (CatBoost, RDKit, Optuna) are mocked to verify orchestration logic.
* **Data Invariants:** Tests lossless splitting and Train / Validation / Test set disjointness.

Run the test suite:
```bash
poetry run pytest tests/
```




## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


## Authors

* **Florian Boser** - *University of Münster*
  <br>
  [![GitHub](https://img.shields.io/badge/GitHub-FlorianBoser-181717.svg?logo=github)](https://github.com/FlorianBoser)
  [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--0550--3822-green.svg)](https://orcid.org/0000-0003-0550-3822)
  [![Email](https://img.shields.io/badge/Email-florian.boser%40uni--muenster.de-blue)](mailto:florian.boser@uni-muenster.de)

* **Jan Christopher Spies** - *University of Münster*
  <br>
  [![GitHub](https://img.shields.io/badge/GitHub-JanCSpies-181717.svg?logo=github)](https://github.com/JanCSpies)
  [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--9793--6319-green.svg)](https://orcid.org/0009-0005-9793-6319)
  [![Email](https://img.shields.io/badge/Email-jan.spies%40uni--muenster.de-blue)](mailto:jan.spies@uni-muenster.de)

* **Frank Glorius** - *University of Münster*
  <br>
  [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0648--956X-green.svg)](https://orcid.org/0000-0002-0648-956X)
  [![Email](https://img.shields.io/badge/Email-glorius%40uni--muenster.de-blue)](mailto:glorius@uni-muenster.de)


## Citation
Publication is available in Open Access at Journal of the American Chemical Society:
[https://doi.org/10.1021/jacs.6c00127](https://doi.org/10.1021/jacs.6c00127)

```
@article{doi:10.1021/jacs.6c00127,
author = {Boser, Florian and Spies, Jan C. and Glorius, Frank},
title = {Yield Prediction of Organic Reactions in Biased Data Sets via Positive-Unlabeled Learning},
journal = {Journal of the American Chemical Society},
volume = {148},
number = {14},
pages = {15066-15075},
year = {2026},
doi = {10.1021/jacs.6c00127},
    note ={PMID: 41921974},
URL = {https://doi.org/10.1021/jacs.6c00127},
eprint = {https://doi.org/10.1021/jacs.6c00127}
}

```


Preprint is available free of charge:
[https://doi.org/10.26434/chemrxiv-2025-hq4rx](https://doi.org/10.26434/chemrxiv-2025-hq4rx)

```
@article{Boser2025,
  title = {Positivity is All You Need (PAYN): A PU Learning Framework for Yield Prediction in Organic Chemistry},
  author = {Boser, Florian and Spies, Jan Christopher and Glorius, Frank},
  journal = {ChemRxiv},
  year = {2025},
  doi = {10.26434/chemrxiv-2025-hq4rx},
  url = {https://doi.org/10.26434/chemrxiv-2025-hq4rx}
}
```
