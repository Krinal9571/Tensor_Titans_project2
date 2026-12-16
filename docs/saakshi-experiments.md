# Saakshi Narayan's experiments

Each row was matched byte-for-byte between the supplied archive's submission.csv and the corresponding supplied Kaggle CSV. Validation numbers come from the archive results.json. Kaggle scores come from the competition submissions page.

| Experiment folder | Submission | Validation all | Public | Private |
| --- | --- | ---: | ---: | ---: |
| [grpo_stepwise](../experiments/saakshi/grpo_stepwise/) | 2 | 94.33% | 0.92777 | 0.93571 |
| [sft_grpo_v2](../experiments/saakshi/sft_grpo_v2/) | 3 | 95.00% | 0.94444 | 0.94047 |
| [grpo_only](../experiments/saakshi/grpo_only/) | 4 | 54.33% | 0.55000 | 0.54047 |
| [grpo_only_v2](../experiments/saakshi/grpo_only_v2/) | 5 | 54.33% | 0.54444 | 0.55952 |
| [long_to_short](../experiments/saakshi/long_to_short/) | 6 | 54.67% | 0.53888 | 0.54047 |
| [sft_plain](../experiments/saakshi/sft_plain/) | 7 | 92.33% | 0.93333 | 0.92619 |

For each experiment, the folder includes archived Python source, results and available run histories in run-records.json, plots, selected adapter weights and configuration, and the supplied submission CSV. Validation rows are the final reported result in each archive, which can differ from the selected checkpoint's score. Consult results.json and run-records.json for checkpoint details.

## Submitted checkpoints

The report's Table 1 uses the checkpoint that was submitted to Kaggle. Numbers come from the printed notebook outputs (validation, 300 questions; Tesla T4 on Colab).

| Experiment folder | Submission | Submitted checkpoint | All | Easy | Medium | Hard | Train time |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| grpo_stepwise | 2 | final (step 300) | 94.3% | 100% | 100% | 83% | 17.2 min |
| sft_grpo_v2 | 3 | GRPO step 200 | 95.0% | 99% | 99% | 87% | SFT 3.4 + GRPO 22.3 min |
| grpo_only | 4 | phase 2, step 200 | 54.7% | 100% | 60% | 4% | 22.0 min |
| grpo_only_v2 | 5 | phase 2, step 300 | 54.7% | 99% | 60% | 5% | 22.4 min |
| long_to_short | 6 | selected by validation | 54.7% | 100% | 58% | 6% | 18.9 min |
| sft_plain | 7 | GRPO final (step 400) | 92.3% | 100% | 99% | 78% | SFT 4.1 + GRPO 20.2 min |

For long_to_short the per-difficulty values are averaged from the printed per-shape accuracies of the selected model.

## Source notebooks

All six runs have their notebook in `notebooks/`, saved as run in Colab with outputs and execution counts: `saakshi_stepwise_grpo.ipynb` (2), `saakshi_sft_grpo_v2.ipynb` (3), `saakshi_grpo_only.ipynb` (4), `saakshi_grpo_only_v2.ipynb` (5), `saakshi_long_to_short.ipynb` (6) and `saakshi_sft_plain.ipynb` (7).
