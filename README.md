# MindSpeak AI model

EEG imagined-speech recognition for the MindSpeak graduation project (CIC, supervisor Dr. Salma Subh).
The model decodes a small set of imagined words from the **8 electrodes of our ADS1299 headset**:
F3, Fz, FC3, C3, Cz, CP3, P3, T7.

**Start here:** open `MindSpeak_AI_Model.html` in any browser. It is the presentation of the AI model: models compared,
nine papers, the leakage problem, fair evaluation, results, a replay of the model on held-out trials, and spoken vs imagined speech.

> All results below come from public datasets using only our 8 electrode sites.
> Recordings from our own headset: **to be tested**. The headset data rate of 250 samples/s: **to verify on the board**.

## Results (fair evaluation: split by trial, official held-out test used once)

BCI Competition 2020 Track 3, 15 people, 5 words (Hello, Help me, Stop, Thank you, Yes), chance 20%:

| Model | Accuracy | People above chance (p < 0.05) |
|---|---|---|
| **Ours: filter-bank Riemannian tangent space + logistic regression** | **28.80% ± 6.09** | 4 / 15 |
| EEGNet | 20.93% ± 5.60 (significantly worse, p = 0.013) | 1 / 15 |
| CNN-2-Bi-LSTM (Elwasify et al. 2026, our reconstruction) | 32.53% ± 5.68 (comparable to ours, p = 0.11) | 9 / 15 |

- **Leakage check:** the same CNN-2-Bi-LSTM gets 99.79% window accuracy with a random split of windows and 31.36% when each trial's windows stay on one side of the split.
- **2 words with up to 5 attempts:** 66.4% (chance 50%).
- **Thinking Out Loud** (10 people, 4 Spanish words, chance 25%, 8 selected electrode sites, retrospective): spoken words 36.44% within session (7/10 above chance), imagined words 25.18% (1/10).

## Run it on your PC (Windows)

```powershell
git clone https://github.com/Belal147/MindSpeak-Ai-Model.git
cd MindSpeak-Ai-Model
powershell -ExecutionPolicy Bypass -File .\Setup_MindSpeak.ps1
```

`Setup_MindSpeak.ps1` creates `venv`, installs `requirements.txt` and runs the unit tests. The tests use synthetic data, so they work before you download anything.
A GPU is optional (used by the deep-learning experiments if PyTorch sees CUDA).

## Datasets (not in the repo: download them into `Data\`)

| Folder | Dataset | Source |
|---|---|---|
| `Data\jeong2022\` | BCI Competition 2020 Track 3, imagined speech (Jeong et al., 2022) | download link: to verify (ask Belal). Expected: `Training set\`, `Validation set\`, `Test set\` with `Data_SampleNN.mat` and `Track3_Answer Sheet_Test.xlsx`; `MANIFEST.tsv` (in the repo) checks every file |
| `Data\thinking_out_loud\` | Thinking Out Loud (Nieto et al., 2022), OpenNeuro ds003626, derivatives only | https://openneuro.org/datasets/ds003626 (`derivatives\sub-XX\ses-0Y\`) |
| `Data\nemar data\` | Nguyen et al. 2017, short words | Zenodo: https://zenodo.org/records/19502794 (`sourcedata\sub-0X.mat`) |

## Main commands (from the project folder)

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests         # tests
.\venv\Scripts\python.exe -B repro_bci2020.py                       # BCI 2020: our model, 8 ch vs 64 ch
powershell -ExecutionPolicy Bypass -File .\Run_MindSpeak_demo.ps1   # replay demo of the runtime (no hardware)
powershell -ExecutionPolicy Bypass -File .\Run_Experiments.ps1      # December experiments 1-4 (log: models\experiments.log)
```

## Files

| File | Role |
|---|---|
| `MindSpeak_AI_Model.html` | Web presentation of the AI model (open in a browser) |
| `bci2020_data.py`, `tol_data.py`, `nemar_data.py` | Dataset loaders, restricted to our 8 sites |
| `repro_bci2020.py`, `repro_check_60ch.py`, `repro_tol.py` | Leak-free evaluation of the model on each dataset |
| `subset_bci2020.py`, `multiattempt_bci2020.py` | Best 2/3/4-word sets; accuracy with several attempts |
| `mindspeak_runtime.py`, `demo_mindspeak.py` | Runtime: per-user calibration, confidence threshold, "please repeat" |
| `exp_tol_mixed.py` | Experiments 1 + 4: mixed spoken + imagined training, 30-40 Hz ablation |
| `exp_elwasify_check.py` | Experiment 2: Elwasify CNN-2-Bi-LSTM, random window split vs trial-level test |
| `exp_eegnet_bci2020.py`, `exp_stats.py` | Experiment 3: EEGNet vs our model; shared statistics |
| `models\exp*\metrics.json` | Saved results of the December experiments |
| `eeg_packets.py`, `live_eeg.py`, `HARDWARE_DATA_CONTRACT.md` | Headset packet format and hardware data contract |
| `tests\` | Unit tests (synthetic data) |
| `MindSpeak_AI_Results_Dec2026.pptx`, `*.docx` | Slides and reports |

## Team

Elmoatasem Bellah, Ahmed Ehab, Belal Zakaria (AI model), Omar Ayman, Menna Allah Ashraf, Tamany Emad, Sara Khaled.
Supervisor: Dr. Salma Subh. Canadian International College.
