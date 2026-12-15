# Operation-Aware GRPO for Arithmetic Reasoning

Code and experiment records for NYU Tandon Deep Learning F26 Project 2. The task is to adapt `Qwen/Qwen2.5-0.5B-Instruct` with LoRA and GRPO under the competition's one-million-trainable-parameter limit.

## Results at a glance

The best Kaggle submission observed for this team was `project2_v6`, version 2: **0.98571 private score** and **0.98888 public score**. Its notebook reports **98.0% overall validation accuracy** (100% easy, 99% medium, 95% hard), with 940,032 trainable parameters. The scored notebook is [here](https://www.kaggle.com/code/krinal9571/project2-v6?scriptVersionId=381016717).

The checked-in source snapshot under `src/` is the earlier, reproducible **SFT + GRPO baseline** from Dec. 4, 2026. It reached 95.0% validation accuracy at its selected GRPO checkpoint. It is kept separate from the later Kaggle result because the final run's source archive and adapter have not yet been added to this repository. Do not cite the baseline files as the exact implementation of the 0.98571 submission.

## Repository layout

```text
configs/    Baseline GRPO run configuration
docs/       Run provenance, data policy, and reproducibility notes
notebooks/  Notebook pointers and clean entry points
results/    Validation-only baseline metrics and plot
src/        Shared parser/prompts, inference, SFT/RFT, and GRPO modules
```

Competition data, test predictions, model weights, and Kaggle credentials are intentionally excluded. Obtain the permitted competition CSVs from Kaggle and keep them outside Git.

## Environment

The baseline used a CUDA GPU and these Python packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Kaggle, enable a GPU accelerator and add the competition data input. The source modules are the reusable components; the original staged experiment ran from a Kaggle notebook and wrote run artifacts under its working directory.

## Reproduction status

The Dec. 4 baseline source modules and configuration are organized here, with its validation summary. A single end-to-end runner and all intermediate run artifacts are not included in the source snapshot. Full orchestration and final-result reproduction for the Dec. 10 `project2_v6` scored version require its exact Kaggle source notebook cells and `project2_v7_artifacts.zip` (including the selected adapter). See [scored run provenance](docs/scored-run-provenance.md) before using the reported best score in a report.

## Rules and inference

The included inference module performs one greedy model generation per row and caps generation at 128 tokens. The answer parser and fixed prompt formats are in `src/common.py`. No arithmetic program is used to answer test expressions. Do not add test labels, external arithmetic-answer corpora, calculators, ensembling, or reranking to the inference path.

## License

No license has been added. Ask the project team before adding one; the base model and competition data retain their own terms.
