# MindSpeak hardware data contract — v2

Status: **specification for firmware and recording software.** Nothing here is measured
on the MindSpeak board yet. Every value marked "confirm" must be checked on the real
hardware and written into the session manifest.

v2 replaces v1. v1 described the old preprocessing (8–40 Hz causal filter, per-window
z-scoring), which was shown to destroy the signal (see MindSpeak_Technical_Report.docx).

## 1. Electrodes

| Item | Value |
|---|---|
| EEG channels (canonical order) | **F3, Fz, FC3, C3, Cz, CP3, P3, T7** |
| Reference | One fixed site for every session, e.g. linked earlobes (as in Nieto 2022) or FCz (as in BCI 2020). **Confirm and record.** Never change it between calibration and use. |
| Bias / DRL | Separate electrode (e.g. AFz or forehead), not one of the 8 |
| Names | Must describe the physical placement. Confirm the ADS1299 channel → electrode wiring map before sending names. |

## 2. Sampling and signal

| Item | Value |
|---|---|
| ADS1299 data rate | **250 samples/s per channel** (confirm in firmware register CONFIG1) |
| Software rate | Resampled to **256 Hz** with polyphase resampling (×128/125) before any model step. Never relabel 250 Hz data as 256 Hz. |
| Bandwidth | Keep the **full band** (no hardware high-pass above 0.5 Hz). 1–4 Hz carried information on BCI 2020. |
| Mains | **50 Hz** in Egypt. No firmware notch is required: the model's filter bank stops at 40 Hz. |
| Units | **Microvolts.** µV = code × (2 × Vref / Gain) / 2^24 × 10^6 for the signed 24-bit code. With Vref = 4.5 V and Gain = 24, 1 LSB ≈ 0.0224 µV. **Confirm Vref and Gain and record them.** |
| Raw counts | Never sent to the model; the receiver rejects anything that is not µV. |

## 3. Stream format

JSON lines (implemented and tested in `eeg_packets.py`), one object per line, no logs mixed in:

```json
{"protocol_version":1,"sequence":0,"first_sample_index":0,"timestamp_us":0,"sample_rate_hz":250,"channel_names":["F3","Fz","FC3","C3","Cz","CP3","P3","T7"],"units":"uV","data":[[...],[...],[...],[...],[...],[...],[...],[...]]}
```

- `sequence` increases by one per packet (wraps at 2^32). `first_sample_index` and `timestamp_us` are monotonic.
- `data`: 8 rows × N samples (1 ≤ N ≤ 256). 10 samples per packet at 250 Hz = 25 packets/s.
- Measure throughput at the chosen baud rate first. JSON needs roughly 115200 baud or more at 250 Hz.
  A compact binary frame can come later as protocol_version 2, with its own decoder and tests.
- Any sequence or sample-index gap invalidates the current trial; the recording app marks it and re-cues.

## 4. Trial timing (recording app → model)

| Item | Value |
|---|---|
| Event marker | Sample index of **cue onset**, written by the recording app on the same clock as the EEG stream |
| Epoch | −0.5 s to +2.6 s around onset at 256 Hz = **795 samples** (same as BCI 2020) |
| Imagery window | 0–2 s after onset |
| Cycle | About 4 s per attempt (cue, 2 s imagery, rest) |
| Commands | 2–3 words (prototype: Stop, Thank you, optionally Help me) plus a rest class |

## 5. Model input and processing (software, not firmware)

Input per attempt: **8 × 795 raw µV at 256 Hz**, channels in canonical order. The software then:

1. Zero-phase band-pass on the whole epoch for each band: 1–4, 4–8, 8–13, 13–30 and 30–40 Hz.
2. Three 1 s windows starting at 0, 0.5 and 1 s after onset.
3. OAS covariance → Riemannian tangent space per band → logistic regression.
4. Probabilities of the three windows averaged into one attempt probability.

No per-window z-scoring. Implemented in `repro_bci2020.py` and `mindspeak_runtime.py`.

## 6. Decision layer

- Up to N = 5 attempts per decision, combined with the product rule. Stop early once confident.
- Act only if the combined top probability ≥ the user's threshold. The threshold is chosen in calibration for 70% accuracy.
- Otherwise the system says "please repeat". Rest is never turned into a command.

## 7. Session manifest (one JSON per recording session)

user id, date/time, session number, firmware version, ADS1299 rate, Vref, Gain, reference site,
bias site, electrode → channel map, impedance or quality notes, cue words, trial count,
dropped or invalid trials, software versions.

## 8. Signal-quality acceptance (before recording a user)

| Check (per channel, 1–40 Hz, 10 s eyes-open rest) | Accept if |
|---|---|
| RMS amplitude | 2–60 µV (confirm on the real headset) |
| Flat or clipped | No samples near ADC full scale; no flat segment > 0.5 s |
| 50 Hz power (49–51 Hz) vs 1–40 Hz power | Ratio < 1 (otherwise fix contact or grounding) |
| Packet loss | 0 gaps during the check |

Values marked "confirm" are starting points to tune on the first real recordings.
