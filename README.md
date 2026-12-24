# Motor imagery EEG classification for a simulated BCI

Can a decoder trained on seven people recognize what two new participants imagined moving? We compare three classifiers on the same recorded EEG trials and translate their decisions into robot commands. This is an offline brain–computer interface (BCI) demonstration. It needs no headset.

**Phase 2 · Warehouse simulation** | [Phase 1 research](https://github.com/girish05a-ui/motor-imagery-eeg-bci/tree/main)

## Launch the 3D warehouse

![Warehouse replay with a correct left prediction and two errors](phase2/preview.png)

Use Git LFS, Python 3.10 and a WebGL 2 browser such as Edge or Chrome. From PowerShell in a new folder, download only the two recordings required for the demo.

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone --branch phase-2-warehouse https://github.com/girish05a-ui/motor-imagery-eeg-bci.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location motor-imagery-eeg-bci
git lfs pull --include="data/processed/A08T_epochs.npz,data/processed/A09T_epochs.npz"
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-replay.txt
.\.venv\Scripts\python.exe -m pytest -q tests/test_replay_handoff.py tests/test_robot_demo.py
.\.venv\Scripts\python.exe -m src.robot_demo
```

Already cloned? From a clean checkout run `git fetch origin` and `git switch phase-2-warehouse`, then start at the LFS pull above. Keep the terminal running. Open [the warehouse](http://127.0.0.1:8765/) and [the dashboard](http://127.0.0.1:8765/dashboard) using the Simulation and Dashboard links at the top of either page. Stop the server with Ctrl+C. For later sessions run just the last command from the repository root.

1. Choose A08 or A09 and press **Random trial**. Watch the three displayed EEG channels and highlighted pipeline stages. Inference uses all 22 channels before the paced animation.
2. Compare robot movements before the cue appears. Use **Replay** to repeat inference, **Top view** to cycle cameras and the trace menu to inspect intermediate signals. Accuracy below each model covers all 288 trials of that participant.
3. In the dashboard select the same participant. Use the matrix to see whether a particular error is frequent. [Three-page team guide](handoff/presentation/Phase2-Warehouse-Guide.pdf) · [Scene details](phase2/README.md)

**Troubleshooting.** A08T_epochs.npz should be 11,976,827 bytes and A09T_epochs.npz 12,031,594 bytes. If they are tiny text pointers, rerun the LFS pull with repository access. For a laptop without WebGL, open [replay.html](handoff/presentation/replay.html) locally and identify it as playback of saved predictions. The dashboard also works offline.

## Build a different simulation without changing the comparison

Create your own branch from this one, for example `git switch -c demo/robot-arm`. Keep the warehouse as the reference. Replace only the 3D renderer in [warehouse.js](phase2/warehouse.js) on your branch. Keep [the UI](phase2/index.html), [playback controller](phase2/scene.js), [inference server](src/robot_demo.py), checkpoints and scores shared.

- Export `bays` in CSP + LDA, EEGNet, CNN + LSTM order and a `draw()` function. Each bay implements `move(action, t)`. An undefined action resets the scene. Progress t runs from 0 to 1. Preserve the camera control.
- Keep 0 = left, 1 = right, 2 = forward, 3 = stop. An arm could reach left, right or forward and hold on stop. A game could move three vehicles on identical courses. Use predictions alone to drive motion. Reveal the cue only for scoring.
- Re-run the two tests above. Compare a repeated trial across all three lanes and check stop, reset and camera controls before sharing your branch.


## Explore the results in a browser

Save [dashboard.html](handoff/presentation/dashboard.html) using GitHub’s **Download raw file** button and open it locally. The single file works offline without Python, EEG files or model weights. Choose A08, A09 or both. Switch between accuracy and macro-F1, inspect class precision and recall, then select a model to see its confusion matrix. Rows are recorded cues and columns are predictions.

![Interactive comparison of three decoders on the two held-out participants](handoff/presentation/dashboard.png)

| Frozen decoder | A08 accuracy | A09 accuracy | Both | Macro-F1, both | Correct |
|---|---:|---:|---:|---:|---:|
| [CSP + LDA](src/models/csp_lda.py) | 40.28% | 41.32% | 40.80% | 0.3609 | 235/576 |
| [EEGNet](src/models/eegnet.py) | 60.76% | 51.39% | **56.08%** | **0.5529** | 323/576 |
| [CNN + LSTM](src/models/cnn_lstm.py), 64 hidden units | 39.93% | 32.29% | 36.11% | 0.3524 | 208/576 |

**EEGNet led on both participants**, scoring 15.28 percentage points above CSP + LDA overall. Its largest confusion was both feet classified as tongue (61 of 144 feet trials). Uniform guessing averages 25% on this balanced task. Testing two participants limits generalization. An incorrect classification produces a visible wrong action, so these scores do not establish safe physical control.

Accuracy counts correct decisions. Macro-F1 gives each class equal weight by averaging its F1 score. Pooled values use all 576 predictions. The CNN + LSTM here is the validation-selected 64-unit model. The original recurrent baseline and the seven development folds are separate experiments.

## From recording to command

1. **Data.** BCI Competition IV dataset 2a, training sessions A01T–A09T. Each participant contributed 288 trials with 72 each for left hand, right hand, both feet and tongue.
2. **Split.** A01–A07 supplied 1,512 training and 504 validation trials. A08 and A09 were reserved for final testing. Only development validation informed neural checkpoint selection.
3. **Signal processing.** Each four-second trial has 22 EEG channels at 250 Hz. Filter at 8–30 Hz with a fourth-order forward/backward Butterworth filter, keep samples 125–874 and normalize with frozen training statistics. This requires a complete epoch. See the [channel order and statistics](handoff/contract.json).
4. **Models.** CSP + LDA learns spatial filters and classifies log-variance features. EEGNet learns temporal and spatial features. CNN + LSTM processes convolutional features as a sequence. All receive the same 22 × 750 window.
5. **Simulation.** Class IDs 0–3 map to left, right, forward and stop respectively. The three robots use independent predictions. The recorded cue is used only to assess the decision.

## Research files and reproducibility

- [Measured metrics](handoff/presentation/metrics.json) and [trial decisions](handoff/presentation/commands.json) underpin the dashboard. Rebuild it with `python handoff/presentation/build_dashboard.py` after changing the template or metrics.
- [Experiment log](results/EXPERIMENT_LOG.md), [catalog](results/experiment_catalog.csv), [matched development benchmark](src/paired_benchmark.py) and [model handoff](handoff/README.md) describe the experiments and checkpoint locations.
- [Cross-subject split](src/create_cross_subject_split.py) derives a separate local archive from the pooled NPZ. To regenerate it in a research checkout, fetch `data/processed/A01-A09T_pooled_split_data.npz` using Git LFS and run `python -m src.create_cross_subject_split`. The large generated archive is excluded from the demo requirements.
- [Original preprocessing guide](handoff/legacy-preprocessing.md) documents the earlier A01 split. [Preprocessing dependencies](requirements.txt) belong in a separate environment. Raw GDF files must be obtained independently.
- [Research draft](paper/motor_imagery_draft.pdf) and [supplement](paper/supplementary_material.pdf) are working documents. Use the archived metrics for the current demo.
