# Nguyen2017 — ShortWords (MOABB re-host notes)

Re-hosted from <https://doi.org/10.1088/1741-2552/aa8235> (Dropbox share).
See `Read_me.txt` in this same archive for the authors'
original notes and attribution request (verbatim copy from
the upstream distribution).

## Filename mapping

| New name      | Original filename | EEG channels |
|---------------|-------------------|--------------|
| sub-01.mat | sub_1_ch64_s_eog_removed_256Hz.mat | 64 |
| sub-02.mat | sub_3_ch64_s_eog_removed_256Hz.mat | 64 |
| sub-03.mat | sub_5_ch64_s_eog_removed_256Hz.mat | 64 |
| sub-04.mat | sub_6b_ch80_s_eog_removed_256Hz.mat | 80 (only first 64 are EEG) |
| sub-05.mat | sub_8g_ch64_s_eog_removed_256Hz.mat | 64 |
| sub-06.mat | sub_12b_ch64_s_eog_removed_256Hz.mat | 64 |

## Paradigm

- Classes: out, in, up
- Sampling rate: 256 Hz (downsampled from 1000 Hz)
- Bandpass: 8-70 Hz (5th order Butterworth) + 60 Hz notch
- EOG artifacts removed by authors
- Imagined-speech window: 5 s per trial (`_last_beep` variable)
- Resting baseline: 2 s at end of trial (`_end_trial` variable)
- EOG channel indices (0-based, relative to first 64): [0, 9, 32, 63]
  (channels [1, 10, 33, 64] in 1-based indexing per authors' readme)

## Data format

Each `.mat` file contains **two** variables:

1. `eeg_data_wrt_task_rep_no_eog_256Hz_last_beep` — a
   `(n_classes, n_trials)` object array where each cell is a
   `(n_channels, 1280)` float matrix (5 s * 256 Hz, speech imagery).
2. `eeg_data_wrt_task_rep_no_eog_256Hz_end_trial` — a
   `(n_classes, n_trials)` object array where each cell is a
   `(n_channels, 512)` float matrix (2 s * 256 Hz, resting baseline).

The MOABB adapter currently only uses `_last_beep`; the resting
baseline is preserved in the files for future use.

The payloads in this zip are **bit-identical** to the authors'
original Dropbox files; only the filenames were normalized to
`sub-NN.mat` to match MOABB's integer subject IDs.
