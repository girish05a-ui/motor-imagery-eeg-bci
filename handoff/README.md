# Recorded-trial replay for Phase 2

**Three-model presentation:** load [commands.json](presentation/commands.json) in the simulator. Every event has a source trial ID, participant and three predicted labels. Pick the model key `eegnet`, `csp_lda` or `cnn_lstm` before playback. [Measured scores](presentation/metrics.json) cover the same 576 A08/A09 trials. Use these as offline accuracy labels. Keep scoring.npz separate from the command handler. The events follow archive order; this file supplies trial-wise decisions, not continuous-time EEG or timestamps.

For model-driven replay call `replay(epoch_volts, channel_names, include_cnn_lstm=True)`. EEGNet and the 64-unit CNN+LSTM use the original validation-selected checkpoints. The fixed CSP+LDA implementation is in src/models/csp_lda.py; run `python -m src.paired_benchmark csp_lda` from the repository root to fit it using the project archive. All three share the packaged contract. A08/A09 are held-out **test** participants. Use the A01–A07 inner validation split for model selection.

Run from the repository root with the research Python environment:

    python -m src.replay_trial

The command exercises both models with deterministic synthetic noise. See contract.json for the frozen channel order, normalization and class map. Pass one **cue-aligned raw epoch in volts** (22 EEG channels, 1000 samples at 250 Hz) to src.replay_trial.replay. It repeats the offline fourth-order 8–30 Hz zero-phase filter, selects samples 125–874, applies the original training statistics and returns two independent class IDs. Already filtered or normalized windows must bypass those preprocessing steps. The utility loads model files per call for clarity; cache those files for a timed application.

Map 0 to left, 1 to right, 2 to forward, and 3 to stop/select. Consume events at cue boundaries. Use results/selected_eegnet_baseline/test_predictions.npz for the first prediction-replay demo. Record raw predictions separately from smoothed commands, reset smoothing at recording boundaries and keep ground truth outside the command path. Continuous two-second sliding windows would require a separately validated decoder and an idle/command policy. No latency or live-control performance has been measured.

The CSP replay model uses the original 1,512 development training trials. The seven fold-specific model files are for the research comparison. Their normalization differs from this package.

Expected synthetic smoke output: EEGNet 2, CSP+LDA 0. These IDs check packaging and preprocessing only; the input has no imagery label. Run python -m pytest -q tests/test_replay_handoff.py to check both results and rejection of reversed channels or 500-sample input.

A real development check used A02T zero-based trial 7. Both models returned class 0 from the raw epoch, matching independent inference on its archived normalized validation window. This checks parity for one trial.
