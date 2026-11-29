# Routing evaluation with Qwen

## Contents

1. [Introduction](#introduction)
2. [What has already been run](#what-has-already-been-run)
3. [Repository map](#repository-map)
4. [Setup](#setup)
5. [Reproduce the results](#reproduce-the-results)
6. [Testing and verification](#testing-and-verification)
7. [How to read the metrics](#how-to-read-the-metrics)
8. [Experimental scope and limitations](#experimental-scope-and-limitations)
9. [Contributions](#contributions)

## Introduction

This repository accompanies the bachelor’s thesis *An Evaluation of Intelligent Routing Systems Supported by LLMs*. It evaluates whether Qwen can turn a natural-language incident description into an `event_impact` function that assigns a severity score to an edge in a routing graph. The evaluation measures the accuracy and validity of those edge scores against reference annotations. It uses a single graph with **52 scored route edges** and does not measure real-world navigation safety.

The primary evaluation uses **216 reviewed scenario–edge observations across 39 incident scenarios**. It compares **17 Qwen configurations** with a no-change baseline, which assigns score 1 to every observation. The two evaluated models are `qwen3-30b-a3b-instruct-2507` and `qwen3.5-397b-a17b`. The main comparisons cover zero-shot and MiniLM cosine 1-, 2-, and 3-shot prompting for both models, plus random 1-, 2-, and 3-shot prompting for Qwen3 30B across base seeds **42, 200, and 2000**.

## What has already been run

**Qwen inference and scoring-function execution have already been completed.** This repository ships the saved edge predictions used in the thesis, including the targeted regeneration after removing the power-outage demonstration. The two Python entry points below reproduce the published evaluation tables locally from those predictions and the final reference. They need **no KISSKI account, API key, network access, or third-party Python packages** once the repository has been downloaded.

The experimental workflow had three steps:

1. **Generate.** Qwen received an incident description, routing context, and any selected demonstrations, then returned Python code for an `event_impact` function.
2. **Score edges.** The archived generated functions were evaluated on the original routing graph. The main prediction export contains **34,476 records**, covering 17 configurations × 39 scenarios × 52 edges. An empty score represents a recorded failure.
3. **Evaluate.** The scripts in this repository join the saved predictions with the reference labels by **scenario ID and edge ID**. They then calculate the aggregate, subgroup, baseline, and reproducibility tables.

The release also includes predictions from **35 fresh generation repeats**, evaluated against the 216-label reference. There are seven repeats each for Qwen3 30B zero-shot, MiniLM cosine 1-, 2-, and 3-shot, and random 1-shot with base seed 42. In the random repeat experiment, the chosen demonstrations are held fixed. This measures variation across fresh generations under that setup. The three-seed main comparison measures variation across different random demonstration selections.

## Repository map

### Evaluation and verification code

| File | Purpose |
| --- | --- |
| [`evaluate_results.py`](evaluate_results.py) | Main offline evaluation. Recalculates the 17 configurations and baseline in both reference scopes, the matched-valid-row MAE table, incident breakdowns, and MiniLM versus random comparisons. |
| [`evaluate_repeats.py`](evaluate_repeats.py) | Recalculates the five settings’ original and fresh-repeat metrics on the 216 labels. Reports agreement with the original, means and sample standard deviations over the seven fresh repeats, and a separate rate-limit recovery comparison. |
| [`metrics.py`](metrics.py) | Shared numerical and classification formulas. Also implements the descriptive mean and sample standard deviation calculations. |
| [`data_io.py`](data_io.py) | Loads the frozen reference, graph and predictions. Checks scenario and edge coverage, score bounds, run IDs, and duplicate prediction keys before evaluation. |
| [`analyze_demonstrations.py`](analyze_demonstrations.py) | Counts name-based functions and reports MiniLM similarity and category overlap by rank. Run `python analyze_demonstrations.py` to reproduce these counts from the archived source without executing the functions. |
| [`.gitignore`](.gitignore) and [`.gitattributes`](.gitattributes) | Keep local output and credentials outside version control and normalize text line endings so CSVs can be compared byte for byte. |

### Frozen input and provenance files

| File | Contents |
| --- | --- |
| [`data/ground_truth_216.json`](data/ground_truth_216.json) | The final 216 reviewed labels. |
| [`data/runs.csv`](data/runs.csv) | Run IDs, model identifiers, demonstration counts, selection methods, and random base seeds for the 17 configurations. Baseline row 0 is calculated by the evaluation script. |
| [`data/main_predictions.csv.gz`](data/main_predictions.csv.gz) | All 34,476 main-run prediction records, keyed by run, scenario and edge. The scripts read the compressed CSV directly. |
| [`data/repeat_predictions.csv.gz`](data/repeat_predictions.csv.gz) | The 7,560 saved repeat records, covering 35 fresh repeats × 216 explicit reference observations. |
| [`data/rate_limit_recovery.csv`](data/rate_limit_recovery.csv) | The 26 later predictions for four missing scenarios in one cosine 1-shot repeat. The repeat script checks that they replace exactly the missing observations in the separate recovery comparison. |
| [`data/generation_artifacts.zip`](data/generation_artifacts.zip) | The routing graph and generation configuration, the reduced benchmark and demonstration bank, the MiniLM rankings, the revised selection plans, and the saved scoring functions. The internal `function_manifest.csv` indexes the main, repeat, and recovery functions. The internal `replacement_manifest.csv` identifies all 28 replacement generations and records their demonstration IDs and scenario seeds. The offline scripts read the graph from the ZIP. |

### Published results

| File | Contents |
| --- | --- |
| [`results/main_216.csv`](results/main_216.csv) | All main configurations and the baseline for both reference scopes. Filter `variant=primary_explicit_216` for the primary thesis table. |
| [`results/matched_mae.csv`](results/matched_mae.csv) | MAE on the observations that every configuration scored within a scope. This table supports direct comparisons with the baseline on the same rows. |
| [`results/minilm_vs_random_216.csv`](results/minilm_vs_random_216.csv) | MiniLM performance versus the three random seeds at each matched Qwen3 30B shot count. Includes the random mean and sample standard deviation. |
| [`results/repeat_summary_216.csv`](results/repeat_summary_216.csv) | Per-setting original result, fresh-repeat mean and sample standard deviation, valid counts, score agreement, and the separately labeled recovery result. |

## Setup

Use **Python 3.10 or later** and Git, or download the public repository as a ZIP. The offline scripts use the Python standard library. There is no dependency installation or API configuration step.

~~~sh
git clone https://github.com/saliab11/LLM_Routing_Thesis_216.git
cd LLM_Routing_Thesis_216
python --version
~~~

If your system uses `python3` or the Windows `py -3` launcher, substitute it for `python` in the commands below. A Download ZIP export works too: extract it and run the Python commands from the folder containing this README.

## Reproduce the results

Run both scripts from the repository root:

~~~sh
python evaluate_results.py
python evaluate_repeats.py
~~~

The scripts read from `data/` and write to `build/` by default. Both accept `--output` if you want another folder, for example `python evaluate_results.py --output local_results`. The committed files under `results/` stay intact when using the default output.

The main script also writes `category_metrics.csv`, `localized_vs_distributed_metrics.csv`, and `distributed_scenario_metrics.csv`. The repeat script also writes `repeat_metrics_216.csv`, which contains individual repeats, their jointly valid score-agreement denominators, and validity counts. The original run is repeat 0. The summaries use repeats 1–7. An `analysis` value of `as_run` preserves the original execution outcome. `infrastructure_recovery` reports the four later retries as a separate analysis.

For an eight-run reproducibility table, use `build/repeat_metrics_216.csv` and include the original run (repeat 0) plus repeats 1–7. Select `analysis=infrastructure_recovery` for cosine 1-shot and `analysis=as_run` for the other settings. Calculate each metric's mean and sample standard deviation across its defined run-level values.

## Testing and verification

To **test the released evaluation**, run `evaluate_results.py` and `evaluate_repeats.py`. They validate their input coverage and regenerate the published tables. From a Git checkout, compare the four generated files with the committed versions. Each command should exit with code 0:

~~~sh
git diff --no-index --exit-code results/main_216.csv build/main_216.csv
git diff --no-index --exit-code results/matched_mae.csv build/matched_mae.csv
git diff --no-index --exit-code results/minilm_vs_random_216.csv build/minilm_vs_random_216.csv
git diff --no-index --exit-code results/repeat_summary_216.csv build/repeat_summary_216.csv
~~~

Both entry points reproduced the four published CSVs byte for byte on Python **3.10.7** and **3.12.3**. An independent offline check of the archived functions and recorded failures matched all **34,476 main prediction records**, **7,560 repeat records**, and **26 recovery records**. The release scripts calculate metrics from the saved edge scores.

For reference, the **original online experiment** used [`scripts/evaluate_lm.py` for zero-shot](https://github.com/saliab11/LLM_Routing_Thesis/blob/1f136cf450e46c0cb56a04cc097f2051c928c5c6/scripts/evaluate_lm.py) and [`scripts/evaluate_lm_selection.py` for MiniLM and random few-shot](https://github.com/saliab11/LLM_Routing_Thesis/blob/1f136cf450e46c0cb56a04cc097f2051c928c5c6/scripts/evaluate_lm_selection.py). Those links point to the archived implementation in the separate experiment repository, which may require separate access. Generating fresh functions requires KISSKI and can yield different predictions. The two offline entry points in this repository are sufficient to reproduce the published metrics.

## How to read the metrics

| Term | Meaning |
| --- | --- |
| Severity | Score 1 means unaffected, scores 2–9 mean affected and traversable, and score 10 means completely impassable. |
| MAE and RMSE | Error in the predicted severity score on valid predictions. Lower is better. RMSE gives more weight to larger errors. |
| Accuracy within ±1 and exact match | Fraction of valid scores within one point of the reference or exactly equal to it, respectively. |
| Affected classification | Treats scores 2–10 as positive. Impassable classification uses score 10 alone as positive. |
| Prediction validity | Valid predictions divided by all observations. Failed predictions remain visible in the counts. The main classification convention treats a failure as no positive prediction. The `_valid_only_` columns report classification over valid rows. |
| Undefined rates | An empty metric cell means its denominator is zero. For example, the no-change baseline’s precision is undefined because it makes no positive calls. Rates are fractions in CSVs. |
| Mean and sample standard deviation | The selection summary uses the three base seeds. The repeat summary uses the seven fresh runs for each fixed setting and shows the original separately. |

## Experimental scope and limitations

Use the **216 explicit annotations as the primary evaluation**. Qwen3.5 397B with one MiniLM-selected demonstration achieved MAE **1.26852** versus **4.01389** for no change, with both scored on all 216 observations.

The **2,028-observation full-network sensitivity analysis** assumes score 1 for the 1,812 unannotated scenario–edge pairs. On the same **2,026 valid rows** across configurations, the no-change baseline had MAE **0.42300** and the best Qwen run had MAE **0.42695**. The assumed labels and matched comparison should accompany any reporting of this result. Category tables include the observation counts because annotated coverage varies by category.

The power-outage scenario was removed from the test set after repeated evaluation attempts failed to complete. It was also removed from the demonstration bank for the final release. Each of the 39 tests has 38 eligible demonstrations under leave-one-out selection. The ordered MiniLM examples stayed the same. For random selection, each test retained its archived scenario seed and seeded ordering. The excluded example was removed from that ordering before taking the first one, two, or three remaining candidates.

Qwen3 30B generated new responses for the **14 changed main prompts** and **two changed prompts in each of seven random one-shot repeats**. The 649 main responses with identical prompts were carried over. The replacements were generated in a later batch. The archived functions and the final 216 reviewed reference labels were then used to rebuild the tables. 

## Contributions

The thesis and reference review are by the repository owner, [saliab11](https://github.com/saliab11). ChatGPT (OpenAI) contributed to the evaluation tooling, verification, and documentation as an AI coding assistant. Qwen generated the archived scoring functions.
