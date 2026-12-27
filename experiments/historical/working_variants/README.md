# Unlinked working variants

These source snapshots preserve intermediate research ideas recovered from local development objects. The suffixes distinguish file revisions and imply no chronology. No reported score is attributed to a draft here. Compare them with the working implementations under [scripts](../../../scripts) and the [experiment record](../../../docs/experiments.md).

These copies are for inspection. Imports and data paths may assume their original script locations. Private case inputs are withheld as described in the [reproduction guide](../../../docs/reproducibility.md). The active training and evaluation workflow does not import these drafts. The original basename is the filename with the final six-character suffix and its preceding underscore removed. For example, the 256-token joint launcher expects the matching 256-token predictor under its original name. Other recorded dependencies can also differ. Do not mix these snapshots into a current run.

| Source | Distinguishing method |
| --- | --- |
| [audit_fewshot_prompt_lengths_00378a.py](audit_fewshot_prompt_lengths_00378a.py) | Three-shot length and retention audit snapshot |
| [build_stage2_targeted_sft_dataset_0314fc.py](build_stage2_targeted_sft_dataset_0314fc.py) | Two-criterion targeted inclusion with alternate criteria |
| [select_fewshot_candidates_0694b3.py](select_fewshot_candidates_0694b3.py) | Earlier class eligibility and candidate ranking |
| [analyze_llama_dev_errors_0756c5.py](analyze_llama_dev_errors_0756c5.py) | Alternative meaningful substring test |
| [train_lora_sft_0ab164.py](train_lora_sft_0ab164.py) | Mistral completion masking |
| [run_lora_sft_predict_full_validation_tc1_0f255d.sh](run_lora_sft_predict_full_validation_tc1_0f255d.sh) | Validation generation limited to 128 tokens with an earlier adapter path |
| [run_qwen_verifier_smoke10_tc1_14c958.sh](run_qwen_verifier_smoke10_tc1_14c958.sh) | Verifier pilot with implicit decision mode |
| [train_joint_entity_target_sft_1b02d2.py](train_joint_entity_target_sft_1b02d2.py) | Alternate train joint entity target sft logic |
| [diagnose_joint_entity_target_tokenization_tc1_278e23.py](diagnose_joint_entity_target_tokenization_tc1_278e23.py) | Alternative token comparison |
| [compare_and_combine_lora_models_29fefd.py](compare_and_combine_lora_models_29fefd.py) | Earlier pair comparison frames |
| [train_lora_sft_35a6e5.py](train_lora_sft_35a6e5.py) | Mistral template with a whitespace-trimming conditional before response text |
| [run_llama3_1_8b_lora_sft_3shot_dev_tc1_38a4b0.sh](run_llama3_1_8b_lora_sft_3shot_dev_tc1_38a4b0.sh) | Three-shot development run with a 3072-token input cap |
| [llama3_1_8b_joint_entity_target_v1_smoke_3b169f.yaml](llama3_1_8b_joint_entity_target_v1_smoke_3b169f.yaml) | Joint pilot using the earlier length-safe inputs |
| [llama3_1_8b_joint_entity_target_v1_smoke_3b3f01.yaml](llama3_1_8b_joint_entity_target_v1_smoke_3b3f01.yaml) | Alternative joint pilot referencing the earlier length-safe files |
| [train_joint_entity_target_sft_4da322.py](train_joint_entity_target_sft_4da322.py) | Raw token audit |
| [train_lora_sft_51588a.py](train_lora_sft_51588a.py) | Earlier response-loss handling |
| [train_joint_entity_target_sft_56fe25.py](train_joint_entity_target_sft_56fe25.py) | Earlier label auditing |
| [joint_entity_target_common_598b35.py](joint_entity_target_common_598b35.py) | Alternative tokenisation probe |
| [finalize_joint_entity_target_length_safe_tc1_62add7.py](finalize_joint_entity_target_length_safe_tc1_62add7.py) | Length-limited joint examples |
| [analyze_learned_selector_v1_failures_63f0e0.py](analyze_learned_selector_v1_failures_63f0e0.py) | Early override analysis |
| [run_llama_evidence_first_pilot_788cbb.py](run_llama_evidence_first_pilot_788cbb.py) | Evidence response parsing and comparison |
| [train_lora_sft_7f579d.py](train_lora_sft_7f579d.py) | Mistral response preservation |
| [run_llama3_1_8b_joint_entity_target_v1_validation_tc1_8e4648.sh](run_llama3_1_8b_joint_entity_target_v1_validation_tc1_8e4648.sh) | Joint validation generation of 256 tokens, paired with the db3492 predictor guard |
| [llama3_1_8b_joint_entity_target_v1_response_only_1epoch_91378b.yaml](llama3_1_8b_joint_entity_target_v1_response_only_1epoch_91378b.yaml) | Response-only joint run referring to the earlier length-safe inputs |
| [predict_lora_sft_a1d8ce.py](predict_lora_sft_a1d8ce.py) | Alternate predict lora sft logic |
| [predict_lora_sft_a3cf1b.py](predict_lora_sft_a3cf1b.py) | Few-shot input diagnostics |
| [train_lora_sft_a554b1.py](train_lora_sft_a554b1.py) | Continuation training and assistant masking |
| [run_lora_sft_predict_full_validation_tc1_b660bd.sh](run_lora_sft_predict_full_validation_tc1_b660bd.sh) | Alternative 128-token validation generation launcher |
| [compare_zero_vs_3shot_dev_baa4a6.py](compare_zero_vs_3shot_dev_baa4a6.py) | Alternative zero-shot versus three-shot comparison checks |
| [run_llama3_1_8b_lora_sft_predict_sft_dev_tc1_c46572.sh](run_llama3_1_8b_lora_sft_predict_sft_dev_tc1_c46572.sh) | Development prediction without an explicit missing-value flag |
| [build_stage2_targeted_sft_dataset_c9d315.py](build_stage2_targeted_sft_dataset_c9d315.py) | Normalised label inclusion rather than literal substring |
| [run_qwen_verifier_disagreements_cadc2d.py](run_qwen_verifier_disagreements_cadc2d.py) | Earlier generative choice handling |
| [predict_joint_entity_target_db3492.py](predict_joint_entity_target_db3492.py) | Joint predictor with an enforced 256-token limit, for comparison with launcher 8e4648 |
| [audit_fewshot_prompt_lengths_e03ff8.py](audit_fewshot_prompt_lengths_e03ff8.py) | Alternative three-shot length audit |
| [run_qwen_verifier_disagreements_e1935a.py](run_qwen_verifier_disagreements_e1935a.py) | Alternative verifier prompts and choice handling |
| [clean_force_dataset_e1d188.py](clean_force_dataset_e1d188.py) | Earlier cleaning policy |
| [run_llama3_1_8b_lora_sft_3shot_dev_tc1_ed1f0e.sh](run_llama3_1_8b_lora_sft_3shot_dev_tc1_ed1f0e.sh) | Earlier three-shot development controls with a 3072-token input cap |
