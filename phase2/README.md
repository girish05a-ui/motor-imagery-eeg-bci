# Robot lab
From the repository root run `python -m src.robot_demo` and open http://127.0.0.1:8765 in Edge or Chrome with WebGL 2 enabled. Stop with Ctrl+C. Use the Phase 1 Python environment and real A08T_epochs.npz and A09T_epochs.npz under data/processed. The server needs the original handoff contract and all three weight files referenced by src/replay_trial.py. Three.js r170 is bundled locally.

Select a participant and press Random trial. The server computes predictions from the full recording before the four-second visual replay. The shaded interval marks the samples retained after filtering. Timing includes loading weights. Each robot moves independently, then the recorded cue appears. Replay repeats inference. Auto play waits three seconds after each result. Top view changes the camera. Percentages are historical full-participant scores, independent of the displayed sample.

Run `python -m pytest -q tests/test_replay_handoff.py tests/test_robot_demo.py` with local data to compare all 576 trials against archived decisions. The older handoff/presentation/replay.html is a cached fallback.

## Warehouse walkthrough
The default perspective, overhead and side cameras cycle with the view button. The wheels, arms, trails and illuminated target pads visualize the model command. Stop raises both arms at base. After the trial use the trace menu to inspect raw, filtered, cropped and normalized arrays. The steps explain an already computed offline decision. Each trial resets the robot pose. See handoff/presentation/Phase2-Warehouse-Guide.pdf for the team script.
