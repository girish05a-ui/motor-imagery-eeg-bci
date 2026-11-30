# Experiment index

| Location under results | Inputs and interpretation |
|---|---|
| selected_eegnet_baseline | Selected EEGNet, original A01–A07 development, A08/A09 historical test |
| cnn_lstm_cross_subject_seed42 | Original 16-unit CNN+LSTM, same protocol |
| cnn_lstm_tuning/catalog.csv | Seven one-change candidates selected on within-development validation |
| cnn_lstm_tuning/hidden64/final_evaluation | Historical test of validation winner |
| cnn_lstm_development_folds | Fixed 16/64 widths, paired unseen A01–A07 participants |
| cnn_lstm_temporal_mean_folds | Identical folds, 16 units, average of 50 LSTM outputs |
| paired_benchmark/csp_lda | Fixed OVR CSP and shrinkage LDA, seven participant folds; separate development-trained replay model |
| paired_benchmark/eegnet | Matched EEGNet fits; only folders with outer_metrics.json contain completed participant scores |

The research manuscript uses outer participant scores. Simulation instructions are in ../handoff/README.md. The chronological record is EXPERIMENT_LOG.md.
