# Experiment Log

## 2026-10-27 — Stage 1 audit and Stage 2 EEGNet smoke test

- Verified `data/processed/A01-A09T_pooled_split_data.npz` is a real 740,961,121-byte NPZ archive, not a Git LFS pointer. It contains finite A01–A09 T-session arrays, 22 channels, 2,592 total trials, and disjoint within-subject partitions.
- Confirmed the existing pooled partition has every participant in train, validation, and test; it is not valid for unseen-participant evaluation.
- Confirmed `data/raw/` and GDF recordings are absent. Processed artifacts are sufficient for the approved cross-subject split; raw-data regeneration is not available locally.
- Added `src/models/eegnet.py` and `tests/test_eegnet_smoke.py`. CPU smoke command passed: `python -m pytest tests/test_eegnet_smoke.py -q` (`1 passed`). PyTorch 2.8.0+cpu; CUDA unavailable.
- `python -u src/check_pooled_data.py` verified pooled keys/shapes/finiteness/disjoint indices. `python -u src/validate_handoff.py` passed 10/10 checks for the legacy A01 archive only.

## 2026-10-27 — Stage 3 cross-subject data contract started

- Approved protocol: A01–A07 development only; A08–A09 final test only. A separately named archive will be generated without changing the existing pooled archive.
- Planned development split: reproducible subject-and-class stratified 75/25 split over all 2,016 A01–A07 trials (1,512 train, 504 validation). Normalization will be fitted solely on the 1,512 training trials and frozen for validation and A08–A09 test.
- No model training, test-set model selection, or CNN+LSTM work has been performed.

## 2026-10-27 — Stage 3 cross-subject artifact and loader completed

- Added `src/create_cross_subject_split.py`. It reconstructs the 2,592 source trials using pooled global indices, preserves the original pooled archive, then writes `data/processed/A01-A07T_dev_A08-A09T_test_cross_subject_data.npz` and its JSON metadata.
- New protocol: A01–A07 are stratified by participant-and-class with seed 42 into 1,512 training and 504 validation trials; all A08/A09 trials form the 576-trial final test set. Each development participant contributes 216/72 train/validation trials; A08/A09 contribute 288 each to test. Labels remain 0–3 and channel order/window remain unchanged.
- Training-only z-score parameters are stored in the new artifact and applied unchanged to validation/test. No A08/A09 samples contribute to the fit.
- Extended `src/load_data.py` with explicit `dataset='a01'` (default/backward compatible), `dataset='pooled'`, and `dataset='cross_subject'` selection. Existing A01 behavior remains the default.
- Added `tests/test_cross_subject_data_contract.py` for legacy compatibility, pooled loader availability, participant separation, source-index separation, shapes, labels/class counts, channel order, and normalization.
- Generator initially exceeded the foreground terminal's 30-second limit during compression and left a partial output. The completion was allowed to finish in a hidden process; final archive and metadata are present. No source archive was modified.
- Completed test commands: `python -m pytest tests/test_cross_subject_data_contract.py::test_legacy_a01_loader_remains_backward_compatible -q` (`1 passed in 17.24s`); `...::test_pooled_loader_is_available_without_changing_legacy_default -q` (`1 passed in 14.67s`); `...::test_cross_subject_participant_separation_shapes_labels_and_normalization -q` (`1 passed in 14.92s`); `...::test_cross_subject_loader_uses_the_separate_artifact -q` (`1 passed in 14.60s`). A combined suite was not used as pass evidence because the terminal time limit interrupted it.
- Completed `python -m pytest tests/test_cross_subject_data_contract.py::test_cross_subject_test_uses_frozen_training_statistics -q` (`1 passed in 18.10s`): the entire A08/A09 normalized test tensor exactly equals raw test data transformed by the stored A01–A07 training mean/std.
- Completed `python -m py_compile src/create_cross_subject_split.py src/load_data.py src/models/eegnet.py` successfully.
- Current status: Stage 3 data contract is implemented and verified; no training has started. Await explicit approval before training EEGNet.

## 2026-10-27 — EEGNet baseline launched

- Added `src/train_eegnet.py` for the fixed approved CPU baseline: seed 42, batch size 32, Adam lr 1e-3, weight decay 1e-4, max 150 epochs, patience 20. It selects only on A01-A07 validation macro-F1 and evaluates A08/A09 once afterwards.
- Syntax compilation passed. Training output is directed to `results/eegnet_training.out.log` and `results/eegnet_training.err.log`; artifacts target `results/eegnet_cross_subject_baseline_seed42/`.

## 2026-11-02 — EEGNet cross-subject baseline completed

- Training command: `python -u -m src.train_eegnet --output-dir results/eegnet_cross_subject_baseline_seed42 --resume`.
- The initial direct-script invocation failed before any epoch because `python src/train_eegnet.py` cannot import the `src` package. It was corrected to module execution. No data or test metrics were produced by the failed invocation.
- The foreground terminal periodically detached from the CPU run; resume support and per-epoch `last.pt` saves were added. The completed run selected the checkpoint strictly by validation macro-F1 from A01-A07.
- Completed at epoch 134 via configured early stopping (patience 20). Best validation epoch: 114; validation accuracy: 0.519841; validation macro-F1: 0.517995.
- One final held-out evaluation then ran on A08-A09: combined accuracy 0.560764, macro-F1 0.552870. Per-subject: A08 accuracy 0.607639 / macro-F1 0.593438; A09 accuracy 0.513889 / macro-F1 0.507095.
- Saved artifacts: `config.json`, `history.jsonl`, `history.json`, `best_validation.pt`, `last.pt`, `metrics.json`, and `test_predictions.npz` in `results/eegnet_cross_subject_baseline_seed42/`.
- Important logging defect: `history.jsonl` contains 200 rows with 66 duplicate epoch numbers and out-of-order entries because an earlier resume used a stale `last.pt`. Final reported results are taken from `metrics.json` and `best_validation.pt`, not inferred from row order. Future resumes must derive their next epoch from the highest recorded epoch and avoid appending duplicate history rows.
- Next required gate: review this EEGNet baseline and approve or reject a small validation-only Stage 4 tuning plan. Do not use A08/A09 during tuning.

## 2026-11-02 — Stage 4 validation-only tuning started

- User approved Stage 4. Updated `src/train_eegnet.py` with explicit `--validation-only` mode and configurable EEGNet capacity/optimizer arguments. This mode writes validation artifacts but returns before loading A08/A09.
- Candidate C1 launched: `python -u -m src.train_eegnet --output-dir results/eegnet_tune_c1_f16_d2 --validation-only --temporal-filters 16`. It changes only temporal filter count from 8 to 16; depth multiplier, dropout, seed, learning rate, weight decay, split, channels, labels, and normalization are unchanged.
- Candidate C1 result is pending. No held-out test evaluation is authorized or performed during tuning.

- C1 launch was rechecked and is now confirmed active. At epoch 8, validation macro-F1 is 0.370726; this is an interim value only, not a model-selection result. `results/eegnet_tune_c1_f16_d2/` contains `config.json`, `history.jsonl`, `last.pt`, and `best_validation.pt`. No test predictions or test metrics were created.

- C1 completed by early stopping at epoch 65. Best epoch 45: validation accuracy 0.466270, macro-F1 0.463580. This is lower than the baseline validation macro-F1 0.517995, so C1 is rejected. A08/A09 were not loaded or evaluated.
- Rationale for C2: C1 shows that increasing temporal capacity harms validation generalization. C2 will retain the baseline architecture (8 temporal filters, depth multiplier 2) and reduce dropout from 0.50 to 0.25 to test over-regularization. It is validation-only and will use the same seed, learning rate, weight decay, data split, and normalization.
- Added `results/experiment_summary.csv` as the Excel-compatible experiment table; it records completed and future experiment results.

- C2 completed by early stopping at epoch 50. Best epoch 30: validation accuracy 0.470238, macro-F1 0.463802. Lower dropout did not improve the baseline, so C2 is rejected. A08/A09 were not loaded or evaluated.
- Candidate C3 rationale: baseline validation measurements are noisy late in training, while both capacity and reduced regularization worsened generalization. C3 retains the original EEGNet architecture and dropout but lowers Adam learning rate from 0.001 to 0.0005. It remains validation-only.

- C3 completed by early stopping at epoch 108. Best epoch 88: validation accuracy 0.484127, macro-F1 0.480497. Lower learning rate did not improve the baseline, so C3 is rejected. A08/A09 were not loaded or evaluated.
- Candidate C4 rationale: increased capacity, reduced dropout, and lower learning rate were all worse. C4 tests reduced spatial-filter capacity only (depth multiplier 1 instead of 2), retaining the baseline temporal filters, dropout, optimizer, seed, split, and normalization. It is the final planned validation-only candidate; any final-test evaluation will use only the selected validation winner.

- C4 completed by early stopping at epoch 61. Best epoch 41: validation accuracy 0.460317, macro-F1 0.448312. C4 is rejected. Increasing patience would not have helped this candidate: each of its epochs 42–61 had lower macro-F1 than epoch 41. A08/A09 were not loaded or evaluated.
- Candidate C5 rationale: rather than extending a plateau at a fixed rate, C5 uses `ReduceLROnPlateau` on validation macro-F1 (factor 0.5 after 8 non-improving epochs) with baseline architecture and hyperparameters. It remains validation-only; max epochs are 150 and early stopping patience is extended to 30 so rate reductions can take effect.

- C5 completed by early stopping at epoch 148. Best epoch 118: validation accuracy 0.500000, macro-F1 0.497763. It outperformed C1–C4 but not the baseline, so C5 is rejected. The learning rate changed from 0.001 to 0.0005 after epoch 72 because `ReduceLROnPlateau` observed 8 epochs without a new best validation macro-F1; later plateau reductions followed the same factor-0.5 rule. A08/A09 were not loaded or evaluated.
- Candidate C6 rationale: all capacity, dropout, rate, and scheduler variants remain below baseline. C6 retains the baseline architecture and optimizer but introduces small training-only label smoothing (0.05) to reduce overconfident class predictions and potentially improve cross-subject generalization. It is validation-only and does not alter labels, preprocessing, normalization, or participant split.

- C6 completed by early stopping at epoch 115. Best epoch 95: validation accuracy 0.503968, macro-F1 0.499798. It improved over C1–C5 but not the baseline, so C6 is rejected. A08/A09 were not loaded or evaluated.
- Candidate C7 rationale: hyperparameter and loss regularization changes failed to beat the baseline. C7 replaces BatchNorm with GroupNorm inside EEGNet while preserving data, split, architecture capacity, optimizer, and seed. GroupNorm does not depend on mini-batch statistics and may improve robustness to cross-subject amplitude/distribution shift. It is validation-only.

- C7 start verified on 2026-11-09. `python -m py_compile src/models/eegnet.py src/train_eegnet.py` and a GroupNorm batch-2 forward/loss/backward smoke check passed (2,932 parameters). Command: `python -u -m src.train_eegnet --output-dir results/eegnet_tune_c7_groupnorm --validation-only --normalization group`. Epoch 1 was written to the C7 history; no A08/A09 data is loaded in validation-only mode.

- C7 completed by early stopping at epoch 66. Best epoch 46: validation accuracy 0.420635, macro-F1 0.413799. GroupNorm materially underperformed the BatchNorm baseline and is rejected. A08/A09 were not loaded or evaluated.
- Stage 4 conclusion: seven controlled validation-only alternatives (higher/lower capacity, lower dropout, lower LR, plateau schedule, label smoothing, and GroupNorm) all scored below the baseline validation macro-F1 0.517995. The selected EEGNet remains the Stage 3 baseline; its one authorized held-out A08/A09 evaluation is already recorded. Stop tuning rather than perform an unbounded search. Next plan gate: approve Stage 5 CNN+LSTM implementation and controlled comparison using the same split/protocol.

## 2026-11-09 — Baseline handoff package and results organization

- Created `results/experiment_catalog.csv`, a detailed Excel-compatible table covering each EEGNet experiment's protocol, input contract, normalization, architecture, optimization, validation result, held-out-test status, and selection outcome.
- Created `results/selected_eegnet_baseline/` as the stable application-integration bundle. It contains the selected best-validation checkpoint renamed to `model_weights.pt`, config, authoritative metrics, held-out predictions, history, and an inference README. Bundle smoke test passed: checkpoint epoch 114 loaded into default BatchNorm EEGNet and produced finite `(1, 4)` logits. SHA-256: `273DA47614592FDC47E26981E9AC8AEF5E1D873AD63B6AC38832AE396F6EF12A`.
- Audited repository structure. Retained all source scripts, notebooks, data, metrics, checkpoints, and figures. Removed only generated Python `__pycache__` directories and seven verified zero-byte temporary logs. No experiment evidence or model/data artifact was removed.
- Stage 5 remains pending explicit approval; no CNN+LSTM implementation or training has begun.

## 2026-11-23 — Git synchronization of preserved EEGNet experiment artifacts

- Read-only Git audit confirmed branch `eegnet-cross-subject-baseline` was synchronized with `origin/eegnet-cross-subject-baseline` at commit `e7c704e` before this change. No tracked files were modified.
- Approved synchronization scope: the complete raw result directories for the selected cross-subject EEGNet baseline and validation-only candidates C1–C7, plus `data/processed/A01-A07T_dev_A08-A09T_test_cross_subject_metadata.json`.
- Explicitly excluded: `data/processed/A01-A07T_dev_A08-A09T_test_cross_subject_data.npz` (741 MB derived archive retained locally), the zero-byte `results/cross_subject_generation.out.log`, caches, raw recordings, and machine/environment files. The archive is protected by the repository Git-LFS rule but is intentionally not part of this synchronization.
- Staged review verified all eight run directories and their configurations, JSON/JSONL histories, metrics, best/last checkpoints, and the baseline held-out predictions. Commit `4e83013` (`Preserve EEGNet tuning experiment artifacts`) contains 51 files: the metadata file, this log update, and 49 experiment-artifact files.

## 2026-11-25 — Stage 5 controlled CNN+LSTM comparison

- Inspected the Stage 5 plan, selected baseline config, loader, split and trainer with Get-Content and rg. PyTorch reports 2.8.0+cpu. Reuse normalized central windows and EEGNet evaluation functions. Preserve seed 42, Adam 0.001, decay 0.0001, batch 32, patience 20 and cap 150.
- Added src/models/cnn_lstm.py and tests/test_cnn_lstm.py. A strided temporal convolution learns 16 multichannel filters; average pooling produces 50 ordered feature vectors for a 16-unit LSTM. Dropout 0.5 precedes four logits.
- Added src/train_cnn_lstm.py using the existing loader, evaluation and metrics functions. Atomic last.pt includes model, optimizer, torch RNG, best weights and ordered history. Resume restores the durable epoch and rewrites JSONL from that checkpoint. Synthetic interruption/resume and CPU forward/backward/eval tests: python -m pytest -q tests/test_cnn_lstm.py (2 passed, 41.41s). Windows pyreadline3 emitted an ignored console destructor error at interpreter shutdown, exit 0.
- Launch command: python -u -m src.train_cnn_lstm. Output directory results/cnn_lstm_cross_subject_seed42 contains config, epoch history and checkpoints as generated. Stdout and stderr captured in sibling cnn_lstm_training logs.
- Training exited 0 after 86 epochs. Best validation epoch 66 (accuracy 0.454365, macro-F1 0.453866). Best checkpoint evaluated on 576 held-out trials: accuracy 0.407986, macro-F1 0.390276. A08 accuracy/F1 0.409722/0.394961; A09 0.406250/0.384386. Python JSON/NumPy inspection verified 86 consecutive history rows, seven output files and 288 predictions per participant. Per-class metrics and confusion matrices are in metrics.json. EEGNet scored higher on validation (0.517995) and held-out macro-F1 (0.552870). Two test participants limit generalization. No tuning or protocol changes.
## CNN+LSTM validation-only tuning

2026-11-25: Inspected baseline config, history, metrics, source and plan. Predeclared seven single changes: filters 32, hidden 32/64, dropout .25, LR .0005, layers 2, batch 64. Keep baseline eligible and break validation macro-F1 ties by lower validation loss. Parameterized src/models/cnn_lstm.py and src/train_cnn_lstm.py; added src/tune_cnn_lstm.py and validation-only coverage in tests/test_cnn_lstm.py. Command python -m pytest -q tests/test_cnn_lstm.py: 3 passed in 223.98s. Launch python -u -m src.tune_cnn_lstm; separate configs, stdout, histories, checkpoints, validation metrics and catalog under results/cnn_lstm_tuning.

- 2026-11-25 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\filters32, override {'filters': 32}.

- 2026-11-25 CNN+LSTM tuning: Completed filters32: epoch 104 of 124, validation F1 0.472404, accuracy 0.474206.

- 2026-11-25 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\hidden32, override {'hidden': 32}.

- 2026-11-25 CNN+LSTM tuning: Completed hidden32: epoch 73 of 93, validation F1 0.417898, accuracy 0.424603.

- 2026-11-25 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\hidden64, override {'hidden': 64}.

- 2026-11-25 CNN+LSTM tuning: Failed hidden64; see hidden64.err.log.

- WinError 5 replacing last.pt after epoch 116. Added bounded PermissionError retries in src/train_cnn_lstm.py and catalog-aware resume in src/tune_cnn_lstm.py. Launched python -u -m src.tune_cnn_lstm --resume to retain completed rows and recover the interrupted experiment.

- 2026-11-25 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\hidden64, override {'hidden': 64}.

- 2026-11-26 CNN+LSTM tuning: Completed hidden64: epoch 111 of 131, validation F1 0.504916, accuracy 0.503968.

- 2026-11-26 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\dropout025, override {'dropout': 0.25}.

- 2026-11-26 CNN+LSTM tuning: Completed dropout025: epoch 97 of 117, validation F1 0.488058, accuracy 0.482143.

- 2026-11-26 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\lr0005, override {'lr': 0.0005}.

- 2026-11-26 CNN+LSTM tuning: Completed lr0005: epoch 17 of 37, validation F1 0.369543, accuracy 0.388889.

- 2026-11-26 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\layers2, override {'layers': 2}.

- 2026-11-26 CNN+LSTM tuning: Completed layers2: epoch 63 of 83, validation F1 0.416801, accuracy 0.414683.

- 2026-11-26 CNN+LSTM tuning: Starting results\cnn_lstm_tuning\batch64, override {'batch_size': 64}.

- 2026-11-26 CNN+LSTM tuning: Completed batch64: epoch 18 of 38, validation F1 0.364497, accuracy 0.384921.

- 2026-11-26 CNN+LSTM tuning: Validation selection: hidden64, macro-F1 0.504916.

## 2026-11-27 — Fixed CNN+LSTM final evaluation

- Rechecked Stage 5 and the selection record. Added src/evaluate_selected_cnn_lstm.py for the approved one-pass evaluation of hidden64 epoch 111 with the existing cross-subject loader and metrics. Command: python -m src.evaluate_selected_cnn_lstm. Save predictions, pooled and participant metrics and checkpoint SHA-256 in hidden64/final_evaluation.
- Final evaluation exited 0. Pooled accuracy 0.361111 (208/576), macro-F1 0.352410. A08 accuracy/F1 0.399306/0.395821; A09 0.322917/0.310934. Validation F1 rose from 0.453866 to 0.504916 but pooled test F1 fell from 0.390276 to 0.352410; EEGNet remains the stronger reference (0.552870 pooled). Results cover two test participants. Close the fixed comparison here.
- 2026-11-27 approved seven-fold comparison. Added src/compare_cnn_lstm_folds.py and optional split_loader in src/train_cnn_lstm.py. Each fold uses the existing train/validation assignments of the six remaining participants, fits channel statistics on their full unnormalized training epochs, then applies the central window. Dataset reader opens development train/val members only. Command: python -m src.compare_cnn_lstm_folds. Separate results/cnn_lstm_development_folds stores fold indices, normalization, checkpoints, histories, metrics, predictions and final comparison.

- 2026-11-27 22:48 development folds: Training results\cnn_lstm_development_folds\A01\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 22:53 development folds: A01 hidden16, epoch 47, outer accuracy 0.343750, macro-F1 0.316659.

- 2026-11-27 22:53 development folds: Training results\cnn_lstm_development_folds\A01\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:01 development folds: A01 hidden64, epoch 73, outer accuracy 0.312500, macro-F1 0.307470.

- 2026-11-27 23:01 development folds: Training results\cnn_lstm_development_folds\A02\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:05 development folds: A02 hidden16, epoch 37, outer accuracy 0.298611, macro-F1 0.259528.

- 2026-11-27 23:05 development folds: Training results\cnn_lstm_development_folds\A02\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:16 development folds: A02 hidden64, epoch 97, outer accuracy 0.256944, macro-F1 0.210976.

- 2026-11-27 23:16 development folds: Training results\cnn_lstm_development_folds\A03\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:23 development folds: A03 hidden16, epoch 108, outer accuracy 0.378472, macro-F1 0.375588.

- 2026-11-27 23:23 development folds: Training results\cnn_lstm_development_folds\A03\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:30 development folds: A03 hidden64, epoch 55, outer accuracy 0.381944, macro-F1 0.382507.

- 2026-11-27 23:30 development folds: Training results\cnn_lstm_development_folds\A04\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-27 23:44 development folds: A04 hidden16, epoch 39, outer accuracy 0.291667, macro-F1 0.209032.

- 2026-11-27 23:44 development folds: Training results\cnn_lstm_development_folds\A04\hidden64, seed 42; best checkpoint selected on inner validation.
- 2026-11-28: A04 hidden64 interrupted after seven history rows. Process check found no active fold trainer. Resuming python -m src.compare_cnn_lstm_folds from last.pt, skipping completed fits.

- 2026-11-28 07:28 development folds: Training results\cnn_lstm_development_folds\A04\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 07:53 development folds: A04 hidden64, epoch 114, outer accuracy 0.295139, macro-F1 0.237740.

- 2026-11-28 07:54 development folds: Training results\cnn_lstm_development_folds\A05\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 07:59 development folds: A05 hidden16, epoch 27, outer accuracy 0.270833, macro-F1 0.179828.

- 2026-11-28 07:59 development folds: Training results\cnn_lstm_development_folds\A05\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 08:10 development folds: A05 hidden64, epoch 58, outer accuracy 0.291667, macro-F1 0.197525.

- 2026-11-28 08:10 development folds: Training results\cnn_lstm_development_folds\A06\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 08:25 development folds: A06 hidden16, epoch 104, outer accuracy 0.246528, macro-F1 0.124950.

- 2026-11-28 08:25 development folds: Training results\cnn_lstm_development_folds\A06\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 08:37 development folds: A06 hidden64, epoch 59, outer accuracy 0.263889, macro-F1 0.148270.

- 2026-11-28 08:37 development folds: Training results\cnn_lstm_development_folds\A07\hidden16, seed 42; best checkpoint selected on inner validation.
- 2026-11-28: A07 hidden16 stopped after 68 recorded epochs. Confirmed no matching process, then resumed using python -m src.compare_cnn_lstm_folds.

- 2026-11-28 10:50 development folds: Training results\cnn_lstm_development_folds\A07\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 10:51 development folds: A07 hidden16, epoch 109, outer accuracy 0.302083, macro-F1 0.280767.

- 2026-11-28 10:51 development folds: Training results\cnn_lstm_development_folds\A07\hidden64, seed 42; best checkpoint selected on inner validation.

- 2026-11-28 11:00 development folds: A07 hidden64, epoch 103, outer accuracy 0.270833, macro-F1 0.253637.

- 2026-11-28 11:00 development folds: All 14 fits complete. Equal-participant mean macro-F1 {16: 0.2494788072036662, 64: 0.2483034503061834}.
- 2026-11-28 verification: recomputed macro-F1 from all 14 outer_predictions.npz files, checked 288 predictions and fold source IDs per fit, and verified 2,016 unique source IDs across each fold's partitions. All checks passed. Equal-participant means 0.249479 (16) and 0.248303 (64); widening gave no consistent gain.
- 2026-11-28 follow-up diagnosis: inspected Stage 4/5 requirements and src/models/cnn_lstm.py. Aggregated the seven hidden16 outer_predictions.npz files with NumPy bincount on y_pred and 4*y_true+y_pred. A05 predictions [160,128,0,0], A06 [1,1,27,259]; pooled Both Feet recall 70/504. Data scarcity versus participant shift cannot be causally separated here. Proposed one fixed temporal-mean readout candidate on the same seven development folds, paired with hidden16. Awaiting approval of this architecture change. These reused development folds provide exploratory comparisons.
- 2026-11-29 temporal-mean experiment approved. Modified src/models/cnn_lstm.py, src/train_cnn_lstm.py and src/compare_cnn_lstm_folds.py to expose a mean readout over 50 recurrent outputs and run seven fixed hidden16 folds. Each fold checks source indices, channels and normalization against its original manifest before training. Command: python -m src.compare_cnn_lstm_folds --temporal-mean. Compare paired outer macro-F1, feet recall and A05/A06 prediction counts.

- 2026-11-29 17:58 development folds: Training results\cnn_lstm_temporal_mean_folds\A01\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 18:03 development folds: A01 hidden16, epoch 55, outer accuracy 0.482639, macro-F1 0.480202.

- 2026-11-29 18:03 development folds: Training results\cnn_lstm_temporal_mean_folds\A02\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 18:34 development folds: A02 hidden16, epoch 39, outer accuracy 0.270833, macro-F1 0.197110.

- 2026-11-29 18:34 development folds: Training results\cnn_lstm_temporal_mean_folds\A03\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 18:41 development folds: A03 hidden16, epoch 48, outer accuracy 0.465278, macro-F1 0.453705.

- 2026-11-29 18:41 development folds: Training results\cnn_lstm_temporal_mean_folds\A04\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 18:52 development folds: A04 hidden16, epoch 53, outer accuracy 0.326389, macro-F1 0.250758.

- 2026-11-29 18:52 development folds: Training results\cnn_lstm_temporal_mean_folds\A05\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 19:04 development folds: A05 hidden16, epoch 51, outer accuracy 0.284722, macro-F1 0.190591.

- 2026-11-29 19:07 development folds: Training results\cnn_lstm_temporal_mean_folds\A06\hidden16, seed 42; best checkpoint selected on inner validation.
- 2026-11-29: CPU smoke verified exact temporal mean across 50 steps, logits and finite gradients. A06 interrupted with 59 history rows; process inventory found no matching trainer. Resumed python -m src.compare_cnn_lstm_folds --temporal-mean from the stored checkpoint.

- 2026-11-29 19:47 development folds: Training results\cnn_lstm_temporal_mean_folds\A06\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 19:48 development folds: A06 hidden16, epoch 45, outer accuracy 0.267361, macro-F1 0.146190.

- 2026-11-29 19:48 development folds: Training results\cnn_lstm_temporal_mean_folds\A07\hidden16, seed 42; best checkpoint selected on inner validation.

- 2026-11-29 19:53 development folds: A07 hidden16, epoch 77, outer accuracy 0.277778, macro-F1 0.264433.

- 2026-11-29 19:53 development folds: results\cnn_lstm_temporal_mean_folds: all 7 fits complete. Equal-participant mean macro-F1 {16: 0.2832843418964491}.
- Temporal-mean conclusion (A01–A07): all seven completed. Mean outer macro-F1 0.283284 vs 0.249479 last-state, gain 0.033806, higher in five folds. NumPy inspection of outer_predictions.npz found 70/504 correct feet trials, unchanged. A05 predicted [164,124,0,0]; A06 [9,5,4,270]. Retain candidate for development; class collapse persists. A08/A09 excluded. One seed and reused development folds limit inference.

- 2026-11-30 18:49 development folds: Starting csp_lda A01 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A01 accuracy 0.548611, macro-F1 0.512688.

- 2026-11-30 18:49 development folds: Starting csp_lda A02 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A02 accuracy 0.250000, macro-F1 0.207882.

- 2026-11-30 18:49 development folds: Starting csp_lda A03 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A03 accuracy 0.479167, macro-F1 0.462359.

- 2026-11-30 18:49 development folds: Starting csp_lda A04 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A04 accuracy 0.385417, macro-F1 0.359591.

- 2026-11-30 18:49 development folds: Starting csp_lda A05 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A05 accuracy 0.267361, macro-F1 0.183456.

- 2026-11-30 18:49 development folds: Starting csp_lda A06 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A06 accuracy 0.232639, macro-F1 0.125777.

- 2026-11-30 18:49 development folds: Starting csp_lda A07 using original fold manifest.

- 2026-11-30 18:49 development folds: csp_lda A07 accuracy 0.305556, macro-F1 0.240700.
- 2026-11-30: pushed CNN+LSTM snapshot d71ea5d to eegnet-cross-subject-baseline. Updated the implementation plan and added src/paired_benchmark.py, an optional model factory in src/train_cnn_lstm.py, and handoff/replay utilities. Fixed four one-vs-rest CSP contrasts, extreme pair per contrast, centered trace-normalized covariance, log variance, automatic shrinkage LDA before scoring. Commands python -m src.paired_benchmark csp_lda and python -m src.paired_benchmark eegnet use existing development fold manifests. Per-fold outputs and scores follow.

- 2026-11-30 18:50 development folds: Starting eegnet A01 using original fold manifest.
- 2026-11-30 handoff and draft verification: all 29 CNN+LSTM history.jsonl files had contiguous epochs and both checkpoints. CSP-LDA scored mean outer macro-F1 0.298922 and pooled accuracy 0.352679; feet 144/504. Added results/RESEARCH_INDEX.md, handoff/contract.json and README, src/replay_trial.py, tests/test_replay_handoff.py and paper/{manuscript.xml,build.py,README.md,motor_imagery_draft.pdf,motor_imagery_draft.tex}. python -m pytest -q tests/test_replay_handoff.py tests/test_cnn_lstm.py tests/test_eegnet_smoke.py: 5 passed. Synthetic replay IDs 2/0; A02T trial 7 raw versus archived normalized input returned 0/0 for both paths. python paper/build.py verified 28 sets of paired outer predictions and rendered the review draft. Matched EEGNet is a separate follow-on run and has no aggregate in this draft.

- 2026-11-30 19:16 development folds: eegnet A01 accuracy 0.496528, macro-F1 0.447549.

- 2026-11-30 19:16 development folds: Starting eegnet A02 using original fold manifest.

- 2026-11-30 19:48 development folds: eegnet A02 accuracy 0.267361, macro-F1 0.226882.

- 2026-11-30 19:48 development folds: Starting eegnet A03 using original fold manifest.
- 2026-11-30 presentation and publication revision. Reviewed the supplied 50-page bioprinting manuscript and 47-page landscape supplement as structural references. Located existing frozen CSP replay weights and all seven fold models via git ls-files. Extracted identical CSP functions into src/models/csp_lda.py, linked from README, and added src/evaluate_csp_lda.py for frozen A08/A09 evaluation plus three-model replay records. Historical neural predictions are reused. src/replay_trial.py also supports the validation-selected CNN-LSTM checkpoint. Matched EEGNet process was already running; no duplicate was launched.
- Presentation verification: python -m src.evaluate_csp_lda succeeded. CSP frozen model SHA-256 9b6096a2055ab7262cbf3e5028c4dacc9fd419bcd7654c7c055d7c642fcff66c. A08 accuracy/F1 0.402778/0.345708; A09 0.413194/0.371180; pooled 0.407986/0.360889. Three predictions per trial exported to handoff/presentation. Raw-epoch replay matched all three archived decisions on A08T and A09T trial 0; python -m pytest -q tests/test_replay_handoff.py passed. Updated paper/manuscript.xml, added paper/build_supplement.py and regenerated both manuscript formats plus the landscape supplement.

- 2026-11-30 21:05 development folds: eegnet A03 accuracy 0.538194, macro-F1 0.540214.

- 2026-11-30 21:05 development folds: Starting eegnet A04 using original fold manifest.

- 2026-12-09 repository audit: git status -sb showed no pending source files. Removed the zero-byte results/cross_subject_generation.out.log after checking its length. Preserved local data, training logs and partial EEGNet fold artifacts. Manuscript and supplement remain drafts.

- 2026-12-09 20:02 development folds: Starting eegnet A04 using original fold manifest.

- 2026-12-09 20:37 development folds: eegnet A04 accuracy 0.326389, macro-F1 0.247097.

- 2026-12-09 20:37 development folds: Starting eegnet A05 using original fold manifest.

- 2026-12-09 21:34 development folds: eegnet A05 accuracy 0.270833, macro-F1 0.191597.

- 2026-12-09 21:34 development folds: Starting eegnet A06 using original fold manifest.

- 2026-12-09 21:51 development folds: eegnet A06 accuracy 0.302083, macro-F1 0.253135.

- 2026-12-09 21:51 development folds: Starting eegnet A07 using original fold manifest.

- 2026-12-09 22:11 development folds: eegnet A07 accuracy 0.260417, macro-F1 0.243482.

- 2026-12-09 completed python -m src.paired_benchmark eegnet. Verified 7 manifests, 288 predictions per fold, contiguous histories, checkpoints and recomputed accuracy/macro-F1. Mean participant macro-F1 0.307137.
Start Phase 2 2026-12-24 | Reviewed demo guide, rubric, src/replay_trial.py and presentation archives. Chose offline robot replay. Added handoff/presentation/build_replay.py to verify and embed the frozen decisions.
Phase 2 2026-12-24 | Added handoff/presentation/template.html and generated replay.html. python handoff/presentation/build_replay.py verified 576 aligned decisions per model, 72 per class per subject. CSP/EEGNet/CNN-LSTM correct 235/323/208. Node mock DOM checked 576/288/288 unique draws, reset and play/pause. Browser visual check pending. Local Python lacked fitz, pypdf and Playwright. Bundled PDFium rendered the guide.
2026-12-24 | Phase 2. Rendered and inspected handoff/presentation/Phase2-Brief.pdf. npm install --prefix .demo-tools three@0.170.0 playwright-core@1.51.1 --no-audit --no-fund --ignore-scripts --fetch-retries=0 succeeded. Ignored local tools in .gitignore. Copied Three.js module and license under phase2. Reuse src.replay_trial.replay on raw 22-channel epochs.
2026-12-24 | Added src/robot_demo.py, phase2/index.html, scene.js, README.md and preview.png. python -m pytest -q tests/test_replay_handoff.py .demo-tools/test_full.py passed 2 tests in 61.71 s. Copied full check to tests/test_robot_demo.py. All 576 labels and 1,728 predictions matched. Three raw microvolt traces of 1000 points per trial. Inference uses all channels before timed replay. Historical percentages come from the prior scoring audit.
python -m src.robot_demo started on 8765 but the isolated listener timed out from Edge. Started the same Handler locally on 8766 outside isolation. node .demo-tools/browser.cjs exercised A08 random and repeat, camera toggle, A09 auto start/stop. Inspected Edge screenshot. No retraining. No headset acquisition.
2026-12-24 | git ls-remote --heads origin and git rev-list verified 0/8 divergence. git push origin eegnet-cross-subject-baseline:main fast-forwarded cd0171b to f3bee30. git switch -c phase-2-warehouse. Git shell emitted access error during local branch operations, checking refs. src/replay_trial.py exposes actual intermediate tensors to src/robot_demo.py. Extended tests/test_robot_demo.py to check dimensions and finite values.
2026-12-24 | git branch -vv confirmed local main and Phase 1 at f3bee30, active phase-2-warehouse. Updated phase2/index.html, scene.js, README.md, preview.png and added warehouse.js. Three perspective bays, wheeled humanoids, targets, trails, cameras and trace selector. python -m pytest -q tests/test_replay_handoff.py tests/test_robot_demo.py passed 2 tests in 23.26s including 576 trials. pyreadline3 emitted a Windows console cleanup warning after success. Served Handler on 8767 for testing. node .demo-tools/warehouse.cjs exited 0 in Edge, exercised A08 trial 254, trace switch, repeat, camera and A09 trial 168 auto start/stop. Generated and visually checked three pages of handoff/presentation/Phase2-Warehouse-Guide.pdf. Phase 2 package includes earlier fallback and brief. Data archives and temporary tooling excluded.
2026-12-24 | Team handoff. Fresh depth-one clone of phase-2-warehouse and git lfs pull for A08T/A09T_epochs fetched 11976827 and 12031594 bytes. python -m pytest -q tests/test_replay_handoff.py tests/test_robot_demo.py passed 2 in 17.45s with existing Python 3.10 environment. Replaced README.md, archived handoff/legacy-preprocessing.md, recorded requirements-replay.txt. python handoff/presentation/build_dashboard.py generated dashboard.html from dashboard.template.html and metrics.json. node .demo-tools/checkdash.cjs verified all nine matrices in Edge and saved dashboard.png.
2026-12-24 | Merged main 1910cda into phase-2-warehouse. Resolved append-only log conflict by retaining both histories. README.md now covers PowerShell setup, LFS checks, branch-specific scene adapter and demo controls. src/robot_demo.py GET /dashboard returned HTTP 200 and matched the standalone file byte for byte in a temporary local server test.
2026-12-24 | Linked phase2/index.html and handoff/presentation/dashboard.template.html with shared same-tab navigation. python handoff/presentation/build_dashboard.py regenerated dashboard.html. Verified Simulation to Dashboard and back in the in-app browser on port 8768. Updated README.md.
