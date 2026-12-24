# Motor imagery EEG classification for a simulated BCI

Can a decoder trained on seven people recognize what two new participants imagined moving? We compare three classifiers on the same recorded EEG trials and translate their decisions into robot commands. This is an offline brain–computer interface (BCI) demonstration. It needs no headset.

**This branch · Phase 1 research**　|　[Run Phase 2 in the warehouse](https://github.com/girish05a-ui/motor-imagery-eeg-bci/tree/phase-2-warehouse)　|　[Download the interactive dashboard](https://github.com/girish05a-ui/motor-imagery-eeg-bci/raw/refs/heads/main/handoff/presentation/dashboard.html)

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

## Run the research handoff

Use Git, Git LFS and Python 3.10. These PowerShell commands run from a new directory. Skip automatic downloads to avoid fetching every processed dataset.

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/girish05a-ui/motor-imagery-eeg-bci.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location motor-imagery-eeg-bci
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-replay.txt
.\.venv\Scripts\python.exe -m pytest -q tests/test_replay_handoff.py
```

The smoke test checks the input contract and two default decoders with synthetic noise. To run all three on the first recorded trial, use the same PowerShell session.

```powershell
git lfs pull --include="data/processed/A08T_epochs.npz,data/processed/A09T_epochs.npz"
.\.venv\Scripts\python.exe -c "import numpy as np; from src.replay_trial import replay; z=np.load('data/processed/A08T_epochs.npz'); print(replay(z['X'][0],z['channel_names'],include_cnn_lstm=True))"
```

Expected IDs for A08 trial 1 are EEGNet 0, CSP + LDA 3 and CNN + LSTM 3. Small text pointers in place of NPZ archives indicate an incomplete LFS download. Check Git LFS access and rerun the scoped pull. For the interactive application switch to the Phase 2 branch and follow its README.

## Research files and reproducibility

- [Measured metrics](handoff/presentation/metrics.json) and [trial decisions](handoff/presentation/commands.json) underpin the dashboard. Rebuild it with `python handoff/presentation/build_dashboard.py` after changing the template or metrics.
- [Experiment log](results/EXPERIMENT_LOG.md), [catalog](results/experiment_catalog.csv), [matched development benchmark](src/paired_benchmark.py) and [model handoff](handoff/README.md) describe the experiments and checkpoint locations.
- [Cross-subject split](src/create_cross_subject_split.py) derives a separate local archive from the pooled NPZ. To regenerate it in a research checkout, fetch `data/processed/A01-A09T_pooled_split_data.npz` using Git LFS and run `python -m src.create_cross_subject_split`. The large generated archive is excluded from the demo requirements.
- [Original preprocessing guide](handoff/legacy-preprocessing.md) documents the earlier A01 split. [Preprocessing dependencies](requirements.txt) belong in a separate environment. Raw GDF files must be obtained independently.
- [Research draft](paper/motor_imagery_draft.pdf) and [supplement](paper/supplementary_material.pdf) are working documents. Use the archived metrics for the current demo.
