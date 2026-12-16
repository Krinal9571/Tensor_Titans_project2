# Tensor Titans — Project 2

NYU Tandon Deep Learning, Fall 2026. We study LoRA and GRPO for integer arithmetic with Qwen2.5-0.5B-Instruct under the one-million-trainable-parameter cap.

## Results

| Member | Run | Public | Private |
| --- | --- | ---: | ---: |
| Krinal Kathiriya | [project2_v6, Version 2](https://www.kaggle.com/code/krinal9571/project2-v6?scriptVersionId=381016717) | 0.98888 | 0.98571 |
| Gurjeet Kaur | [Qwen Arithmetic Targeted GRPO, Version 2](https://www.kaggle.com/code/gurjeetkaur0005/qwen-arithmetic-targeted-grpo?scriptVersionId=381170378) | 0.99444 | 0.97857 |
| Saakshi Narayan | SFT + GRPO v2, submission (3) | 0.94444 | 0.94047 |

Kaggle leaderboard scores are separate from validation accuracy. See [team results](docs/team-results.md) and [Saakshi's experiment index](docs/saakshi-experiments.md).

## Repository map

- [experiments/krinal-scored/](experiments/krinal-scored/): exported scored-run adapter, configs, 600-row submission CSV, inference/training sources, validation results and plots. See its [README](experiments/krinal-scored/README.md).
- [experiments/saakshi/](experiments/saakshi/): six archived runs with code, configs, metrics, plots, adapters and CSVs.
- [experiments/krinal-v7/](experiments/krinal-v7/): modules extracted from a local notebook export.
- [notebooks/](notebooks/): team notebook exports. Local Krinal notebooks are not established as byte-identical to the scored Kaggle notebook.
- [src/](src/), [configs/](configs/) and [results/](results/): the earlier SFT + GRPO baseline (95.0% validation), not the scored Krinal implementation.
- [report/draft/](report/draft/): LaTeX report and figures. [docs/](docs/) contains provenance and data-handling notes.

The scored adapter is at experiments/krinal-scored/final_adapter/adapter_model.safetensors; its adapter_config.json specifies mixed-rank B (up/down rank 3, o rank 2, v rank 1; 940,032 parameters). The submission file is experiments/krinal-scored/submission.csv (600 rows, id,answer; no invalid sentinel values found locally). Competition CSVs and Kaggle credentials are excluded.

## Environment and inference

From the experiment folder, with authorized competition data present:

~~~bash
cd experiments/krinal-scored
python -m pip install -r ../../requirements.txt
python inference.py --adapter final_adapter --data test.csv --output submission.csv
~~~

The model is Qwen/Qwen2.5-0.5B-Instruct; decoding is greedy with a 128-token generation cap. The adapter run config supplies the prompt unless --prompt is provided. The saved Kaggle output reports zero invalid predictions.

## Training and seeds

The authoritative source for the scored workflow is [project2_v6, Version 2](https://www.kaggle.com/code/krinal9571/project2-v6?scriptVersionId=381016717); run that notebook's cells in order. The archived stage script accepts a JSON config:

~~~bash
cd experiments/krinal-scored
python train_grpo.py --config path/to/grpo_config.json
~~~

This CLI needs train.csv, any configured training-ID file, and the initialized SFT adapter at the path in the config (runs/sft/adapter). Those inputs are not included, so this folder alone cannot rerun training or reproduce the selected checkpoint. The exported run_config.json records seed 42, but does not preserve a complete per-run config for both GRPO runs reported by the notebook. Its targets field conflicts with the mixed-rank adapter config; treat the adapter config as authoritative for adapter architecture and the run config as incomplete stage metadata. The exact local inference entry point is the command above.

The report discloses that generated labeled questions contributed to checkpoint selection; no course-staff approval is claimed. Check course requirements before submission or public distribution of adapters and prediction CSVs.
