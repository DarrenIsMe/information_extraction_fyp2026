# R2 weak-field auxiliary configurations

- `llama3_1_8b_r2_a_aux_response_only_1epoch.yaml` trains a fresh LoRA adapter on the R2-A structured auxiliary task.
- `llama3_1_8b_r2_b_original_force_response_only_1epoch.yaml` continues the R2-A adapter on the untouched original seven-field `direct_json_v2` task.

Both preserve the locked Llama baseline model, 4-bit/LoRA settings, seed, maximum sequence length, response-only loss, optimizer settings, and one-epoch setting. R2-B adds only the required initial-adapter path and isolated output path; its train/dev files are the original FORCE SFT JSONLs.

