# Code for the report

Reference copy of the core code behind `Final_Report/`: the Ehrlich benchmark, the
initialization (genetic algorithm, supervised fine-tuning), the MargE baseline and its
search, the evolution-strategies (ES) optimizer, the development experiments and the
out-of-sample tests.

This is a snapshot for reading, not a package that runs as it is. It holds no data, no
model checkpoints, no results and no tests. The inputs can be rebuilt with the setup
scripts below; the base models (`EleutherAI/pythia-160m`) come from Hugging Face.

## Layout

| Folder | Contents |
|---|---|
| `src/llome_es/` | the library |
| `scripts/` | one script per experiment or build step, plus the helpers they import |
| `configs/` | the configurations of the runs the report uses |
| `MANIFEST.json` | the source commit, the list of files, and which files were edited in this copy |

Scripts add `src/` to the import path themselves; run them from this folder, for
example `python scripts/run_marge.py --help`. Package versions are in `requirements.txt`.

## Library (`src/llome_es/`)

| Module | What it does |
|---|---|
| `oracle/` | the Ehrlich function and `TrackedOracle`, which counts and logs every evaluation |
| `benchmarks.py` | the pinned benchmark instances |
| `data/` | the genetic algorithm that builds the initial archive, and the edit pairs for fine-tuning |
| `sft/` | LoRA fine-tuning, tokenization, parsing of generated sequences |
| `marge/` | the MargE loss, reference likelihoods, training, and the iterative runner |
| `search/` | seed selection, iterative refinement, candidate acquisition |
| `es/` | the shared evaluator and rewards, search spaces (rank scaling, SVD), the antithetic estimator and optimizer, the iterative loops, the adaptive diagonal Gaussian |

## Scripts by report section

| Report section | Scripts | Configurations |
|---|---|---|
| Setup: benchmark and initialization | `make_ehrlich_instance.py`, `generate_ga_dataset.py`, `build_sft_dataset.py`, `train_sft.py`, `build_es_prompts.py`, `check_env.py` | `configs/ehrlich/`, `configs/sft/` |
| 6.1 LLOME baselines | `run_marge.py` (MargE and the frozen-SFT control) | `configs/marge/b5_pilot_*`, `d1a_*`, `d1b_*` |
| 6.2 Plateau investigation | `score_unselected_pools.py`, `search_scaling.py`, `search_scaling_panels.py`, `plateau_seed_panels.py`, `landscape_diagnostics.py`, `landscape_followup.py`, `landscape_scan.py`, `crossed_generation.py`, `mutation_baseline.py` | `configs/diagnostics/` |
| 6.3 ES gradient estimation | `perturbation_sensitivity.py`, `single_update_validation.py`, `phase4_signal.py`, `rank_gradient_transfer.py`, `es_v4a_fixed_state.py`, `es_v4b_sampling.py` | `configs/diagnostics/es_v4a_*`, `es_v4b_*`, `configs/es/phase4_revised.json` |
| 6.4 Search-space parameterization | `calibrate_parameterizations.py`, `svd1_rank_geometry.py`, `product_svd_checks.py`, `product_svd_calibration.py`, `product_svd_reward_signal.py`, `product_svd_single_update.py`, `product_svd_iterative_kl.py`; the fifteen-round runs use `iterative_es_v5.py` | `configs/diagnostics/product_svd_*`, `svd1_*`, `configs/es/product_svd_iterative_*` |
| 6.5 Iterative isotropic ES | `iterative_es_v5.py` (the runner of every iterative ES run), `es_v5_validation.py` (the mean model on fixed validation prompts) | `configs/es/m4d_v2_*`, `m4d_v3_*`, `m4d_v5_*`, `m4d_v6_*`, `m4d_v7_*` |
| 6.6 Adaptive Gaussian ES | `iterative_es_v5.py`, `es_adaptive_distribution.py`, `es_m6_sigma.py`, `es_adaptive_study.py` | `configs/es/m5_adaptive_*`, `m6_covariance_*`, `configs/diagnostics/es_m6_sigma_v1.json`, `es_adaptive_cpu_v1.json` |
| 6.7 Out-of-sample optimization | `ehrlich_oos.py` (instances and registry), `ehrlich_oos_es.py`, `ehrlich_oos_svd.py`, `ehrlich_oos_adaptive.py` (configuration builders and checks), `run_marge.py`, `iterative_es_v5.py`, `panel_evaluation.py` (archive and independent prompts), `oos_policy_kl.py` | `configs/benchmarks/`, `configs/marge/oos0*`, `configs/es/oos0*`, `configs/eval/` |

The other files in `scripts/` are helpers these scripts import (shared numerics, figure
and report writers, the earlier loops the current runner builds on).

## What is not here

- **Data.** The genetic-algorithm archives, fine-tuning datasets, prompt panels and
  stored SVD bases. They are built by `generate_ga_dataset.py`, `build_sft_dataset.py`,
  `build_es_prompts.py`, `ehrlich_oos.py` and `ehrlich_oos_svd.py bases`. Several
  diagnostics also have frozen input files (`*_inputs.json`) that their `freeze` stage
  writes.
- **Checkpoints and results.** Adapters are trained with `train_sft.py`; run outputs are
  written by the runners.
- **Tests, analysis scripts and working documents.** Docstrings and configuration notes
  refer to files under `docs/`, `tests/`, `data/` and `results/` of the full project;
  those references do not resolve in this copy.

## Notes on the configurations

- A configuration records what was run, including the hashes of its inputs. Without the
  data those checks cannot pass here.
- The free-text `note` fields of the project's configurations are removed in this
  copy, a few phrases and default paths are reworded, and the hashes by which files
  refer to each other are updated to match. `MANIFEST.json` lists the edited files;
  every other file is byte-identical to the source commit it names.
- An `approval` block records that a configuration was fixed before its run; the
  runners refuse a configuration without one.
- `configs/ehrlich/` holds the full definition of each benchmark instance, including
  the five out-of-sample instances.

## Third-party code

Parts of the library are adapted from the authors' implementation of LLOME
(MIT License); see `THIRD_PARTY_NOTICES.md`.
