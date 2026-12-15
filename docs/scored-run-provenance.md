# Scored Kaggle run provenance

## Verified Kaggle record

The Kaggle submission details page identifies `project2_v6`, version 2, as complete with private score **0.98571** and public score **0.98888**. The corresponding notebook version is [project2_v6 version 2](https://www.kaggle.com/code/krinal9571/project2-v6?scriptVersionId=381016717).

The notebook output reports:

- Validation exact-match accuracy: **98.0% overall**, **100.0% easy**, **99.0% medium**, **95.0% hard** (300 validation examples).
- Trainable LoRA parameters: **940,032**, under the 1,000,000 cap.
- Inference: greedy decoding, one completion, maximum 128 new tokens; 0 invalid predictions on the 600-row test file.
- Selected adapter in that run: the weight average of late GRPO checkpoints (`runs/soup_late`).

## Source availability

The notebook output tree contains `common.py`, `inference.py`, `train_grpo.py`, `rft_sft.py`, and `project2_v7_artifacts.zip`. The archive is listed as 4.85 MB in Kaggle, but it could not be transferred into this workspace during repository preparation. The source currently checked into `src/` instead comes from an earlier artifact snapshot dated Dec. 4, 2026. Its best validation accuracy was 95.0%, so it is not interchangeable with the scored run.

Before treating this repository as a complete reproduction of the scored model, add the exact source files and config from the Dec. 10 Kaggle run, inspect them for competition-rule compliance, and only then document a command that reproduces that run. Do not upload the private test file, test labels, raw test completions, or credentials.
