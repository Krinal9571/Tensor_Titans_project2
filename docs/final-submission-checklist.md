# Final submission checklist

Status as of Dec. 15, 2026.

- [x] Scores confirmed on the Kaggle submissions page. Best private: 0.98571 (`project2_v6` v2, public 0.98888). Best public: 0.99444 (Gurjeet's `Qwen_Arithmetic_Targeted_GRPO` v2, private 0.97857). See [team results](team-results.md).
- [ ] Final Kaggle selection: no submission is marked as selected (0 of 2), so Kaggle auto-selects the two best public scores. Select the intended submissions if the competition still allows it. (Krinal)
- [ ] Compare the [saved adapter, CSV and inference script](../experiments/krinal-scored/) with the selected Kaggle submission. The first prediction rows match; the full top-level CSV has not been compared. (Krinal)
- [ ] Check the scored version against the report. The scored archive's adapter is the mixed LoRA (up/down r=3, o r=2, v r=1; 940,032 parameters; two GRPO seeds; 98.0% validation, 95% hard). The report describes the final adapter A as attention LoRA r=7 (946,176 parameters; four seeds; 98.7%, 97% hard). `final_adapter/run_config.json` also lists r=7 on q,k,v,o, which disagrees with its `adapter_config.json`. (Krinal)
- [ ] Review the report's red notes, figures, references and contributions; confirm the 8-page limit and compile the final PDF. Saakshi's notes are resolved. Figure 2 still plots 54.3 for the GRPO-only bar; the submitted checkpoint scored 54.7. (Krinal, Gurjeet)
- [x] The report's compliance statement discloses the synthetic evaluation used in checkpoint selection.
- [ ] Ask course staff about the synthetic-evaluation diagnostic, and rerun checkpoint selection with validation only. (Krinal)
- [x] The repository is public.
- [ ] Each team member uploads the PDF to Brightspace (Dec. 15, 11:59 pm ET; confirm in the course portal).
- [x] No competition CSVs or Kaggle credentials in the repository tree. Submission CSVs and adapters are included on purpose; see [data and compliance](data-and-compliance.md).
