# Revised FORCE Configurations

`llama3_1_8b_r1_event_revision_response_only_full_1epoch.yaml` is the prepared, unexecuted R1 configuration. It differs from the locked Llama baseline config only in `train_file`, `dev_file`, and `output_dir`.

No training configuration has been executed in this phase. All configs must write only to revised-FORCE output paths and preserve the approved experimental controls. A revised experiment may read immutable original FORCE inputs when required by its control design.

`r2_weak_field_aux/` contains the prepared two-stage R2 configuration pair. R2-A adds structured weak-field mention/relation supervision. R2-B continues that adapter on the untouched original `direct_json_v2` files so the final task and original FORCE event-label policy remain unchanged.
