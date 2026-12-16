# Operation-Aware GRPO for Arithmetic Reasoning

Code and experiment records for NYU Tandon Deep Learning F26 Project 2. The task is to adapt `Qwen/Qwen2.5-0.5B-Instruct` with LoRA and GRPO under the competition's one-million-trainable-parameter limit.

## Results at a glance

The team's highest **public** score is **0.99444** (179/180), from Gurjeet's [`Qwen_Arithmetic_Targeted_GRPO`, version 2](https://www.kaggle.com/code/gurjeetkaur0005/qwen-arithmetic-targeted-grpo?scriptVersionId=381170378) (private 0.97857). The highest **private** score, which decides the final ranking, is **0.98571**, from `project2_v6`, version 2 (public 0.98888). Its notebook reports **98.0% overall validation accuracy** (100% easy, 99% medium, 95% hard), with 940,032 trainable parameters. The scored notebook is [here](https://www.kaggle.com/code/krinal9571/project2-v6?scriptVersionId=381016717).

The checked-in source snapshot under `src/` is the earlier, reproducible **SFT + GRPO baseline** from Dec. 4, 2026. It reached 95.0% validation accuracy at its selected GRPO checkpoint. It is kept separate from the later Kaggle result, whose saved adapter, source modules and submission CSV are in `experiments/krinal-scored/`. Do not cite the baseline files as the exact implementation of the 0.98571 submission.

## Repository layout

```text
configs/              Baseline GRPO run configuration
docs/                 Run provenance, data policy, team results and reproducibility notes
experiments/          Saved run outputs: Krinal's scored run (adapter, source, submission CSV),
                      extracted v7 modules, and Saakshi's six runs (adapters, source, metrics, CSVs)
notebooks/            Team notebooks (Saakshi's six with their run outputs)
report/draft/         Working copy of the report LaTeX and figures
results/              Validation-only baseline metrics and plot
src/                  Shared parser/prompts, inference, SFT/RFT, and GRPO modules (Dec. 4 baseline)
project2-source.zip   Archived project source
requirements.txt      Python dependencies
```

Competition data (the train, validation and test CSVs) and Kaggle credentials are excluded. The submitted prediction CSVs and LoRA adapters under `experiments/` are included on purpose, because the project handout asks for the final adapter and submission CSV in the repository. Obtain the competition CSVs from Kaggle and keep them outside Git.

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

