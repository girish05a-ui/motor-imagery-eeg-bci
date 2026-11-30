# Recorded-trial replay for Phase 2

Run from the repository root with the research Python environment:

    python -m src.replay_trial

The command exercises both models with deterministic synthetic noise. See contract.json for the frozen channel order, normalization and class map. Pass one **cue-aligned raw epoch in volts** (22 EEG channels, 1000 samples at 250 Hz) to src.replay_trial.replay. It repeats the offline fourth-order 8–30 Hz zero-phase filter, selects samples 125–874, applies the original training statistics and returns two independent class IDs. Already filtered or normalized windows must bypass those preprocessing steps. The utility loads model files per call for clarity; cache those files for a timed application.

Map 0 to left, 1 to right, 2 to forward, and 3 to stop/select. Consume events at cue boundaries. Use results/selected_eegnet_baseline/test_predictions.npz for the first prediction-replay demo. Record raw predictions separately from smoothed commands, reset smoothing at recording boundaries and keep ground truth outside the command path. Continuous two-second sliding windows would require a separately validated decoder and an idle/command policy. No latency or live-control performance has been measured.

The CSP replay model uses the original 1,512 development training trials. The seven fold-specific model files are for the research comparison. Their normalization differs from this package.

Expected synthetic smoke output: EEGNet 2, CSP+LDA 0. These IDs check packaging and preprocessing only; the input has no imagery label. Run python -m pytest -q tests/test_replay_handoff.py to check both results and rejection of reversed channels or 500-sample input.

A real development check used A02T zero-based trial 7. Both models returned class 0 from the raw epoch, matching independent inference on its archived normalized validation window. This checks parity for one trial.
