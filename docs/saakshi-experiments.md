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

Source notebooks are [stepwise GRPO](../notebooks/saakshi_stepwise_grpo.ipynb) and [SFT + GRPO v2](../notebooks/saakshi_sft_grpo_v2.ipynb). Notebook outputs were cleared. Other experiments are represented by the supplied source modules and run artifacts.
