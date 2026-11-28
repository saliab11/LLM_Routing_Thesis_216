# Routing evaluation with Qwen

This repository contains the final evaluation for the bachelor’s thesis *An Evaluation of Intelligent Routing Systems Supported by LLMs*. The primary evaluation covers **216 reviewed scenario–edge observations across 39 scenarios**. It compares 17 configurations of Qwen3 30B and Qwen3.5 397B with a no-change baseline that assigns score 1 to every edge.

## Recalculate the tables

Run both commands from the repository root with Python 3.10 or later. They use the standard library and saved predictions. They do not start an LLM client or execute generated Python functions.

~~~sh
python evaluate_results.py
python evaluate_repeats.py
~~~

- [evaluate_results.py](evaluate_results.py) produces the main tables, category and scenario breakdowns, matched-row MAE, and MiniLM versus random selection comparisons.
- [evaluate_repeats.py](evaluate_repeats.py) compares seven fresh Qwen3 30B generations per setting to their original run. The settings are zero-shot, MiniLM cosine 1–3 shot, and random 1-shot with base seed 42.
- [results/](results/) contains verified final CSVs for reading and citation. Both scripts write fresh copies and additional detail to the ignored `build/` directory by default.

The retained 186 original annotations are part of the 216-label reference. The additional 30 were drafted with AI assistance and reviewed by the thesis author. The saved predictions and final labels are the inputs for reproducing the published tables. Earlier result tables are kept separately in the [experiment repository](https://github.com/saliab11/LLM_Routing_Thesis).

## Inputs and generation provenance

- [data/ground_truth_216.json](data/ground_truth_216.json) defines the final reference. [data/runs.csv](data/runs.csv) maps run IDs to models, shot counts, selection methods, and base seeds.
- The compressed prediction CSVs hold one row per scenario–edge prediction. An empty prediction records a failure. The main table contains **34,476 rows**. The fresh-repeat table contains **7,560 rows** on the explicit reference. The quota-recovery CSV holds only the 26 later predictions for four missing scenarios.
- [data/generation_artifacts.zip](data/generation_artifacts.zip) preserves the exact graph, benchmark inputs, demonstration bank, rankings, frozen selection plans, and generated functions. Its `function_manifest.csv` indexes the main and repeat functions, including the separate recovery files.
- Online generation was already split into [evaluate_lm.py](https://github.com/saliab11/LLM_Routing_Thesis/blob/1f136cf450e46c0cb56a04cc097f2051c928c5c6/scripts/evaluate_lm.py) for zero-shot and [evaluate_lm_selection.py](https://github.com/saliab11/LLM_Routing_Thesis/blob/1f136cf450e46c0cb56a04cc097f2051c928c5c6/scripts/evaluate_lm_selection.py) for MiniLM and random few-shot. These links identify the archived implementation. Fresh generation requires a KISSKI key and can produce different scores.

The 39 evaluated targets exclude `power_outage_blood_storage` after repeated incomplete execution attempts. The scenario remained in the frozen 40-incident demonstration bank, with the target excluded from its own candidate pool. The frozen demonstrations predate the final evaluation annotations.

## Reading the results

- **Primary:** 216 explicitly labeled observations. Qwen3.5 397B cosine 1-shot had MAE **1.26852** versus **4.01389** for the no-change baseline, with both scored on all 216 observations.
- **Full-network sensitivity:** 2,028 observations, with score 1 assumed for 1,812 unannotated pairs. On the same 2,026 valid rows across configurations, no change had MAE **0.42300** versus **0.42695** for the best Qwen run. Use the matched-row result for that comparison.
- Numerical metrics use valid predictions and report the number of failures. In the main binary convention an invalid score is treated as no positive prediction. The valid-only convention is also exported. Affected scores are 2–10 and impassable scores are 10. Rates are fractions in the CSVs.
- Random-selection means and sample SDs describe three demonstration seeds. Fresh-repeat means and sample SDs describe seven generations per setting and exclude the original. The four-scenario rate-limit recovery is a separate sensitivity result. Its inputs match the original prompt setup, and the requests occurred later.

## Contributions

The thesis and reference review are by the repository owner, [saliab11](https://github.com/saliab11). ChatGPT (OpenAI) contributed to the evaluation tooling, verification, and documentation as an AI coding assistant. Qwen generated the archived scoring functions.
