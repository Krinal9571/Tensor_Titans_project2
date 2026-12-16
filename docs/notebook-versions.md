# Notebook versions and reproduction

The notebooks in `notebooks/` are local source exports with cell outputs and execution counts removed, except Saakshi's six notebooks, which are the run versions with their saved outputs. They retain the original code. Competition input CSVs and saved generations are excluded. Saakshi’s supplied prediction CSVs and selected adapters are stored separately under experiments/saakshi/.

- `krinal_project2_v6_local.ipynb` is the local project2-v6 export. Its saved output before cleaning reported 98.67% validation accuracy for the selected late weight average. It is an earlier variant than the scored Kaggle v2 page, whose setup uses mp2_v7.
- `krinal_project2_v7_local.ipynb` is the local project2_v7_kaggle export. Its setup and embedded modules are consistent with the visible scored notebook's setup. The exact Kaggle version identity has not been independently verified from the export metadata. The extracted modules under `experiments/krinal-v7/src/` come from this local export.
- `gurjeet_qwen_targeted_grpo.ipynb` and `gurjeet_mp2_v9_standalone.ipynb` are local exports of the two linked Gurjeet experiments. Consult the Kaggle links in team-results.md for scores.

## Running

Use a GPU notebook environment, attach the authorized competition input, and run the notebook cells in order. The Krinal notebook can reuse earlier RFT samples and adapters when present. A clean run may require substantial GPU time and may yield different results. The embedded modules are written to the working directory by the notebook. The notebook controls training, checkpoint selection and inference.

## Review before submission

The local v7 notebook's fresh evaluation generator checks generated expressions against the test expressions to exclude duplicates. It also computes labels for generated expressions. Check the official competition rules with the instructor before including this evaluation in a graded report. The inference module uses greedy model generation and the fixed FINAL parser. The code is preserved as exported for provenance.

The saved adapter and predictions are included in [krinal-scored](../experiments/krinal-scored/). Intermediate artifacts are excluded. To reproduce the exact submitted output, confirm the Kaggle version and its required input artifacts. Keep competition input data private. The prediction files are published because the handout asks for the submission CSV in the repository.
