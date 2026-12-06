"""Local Nguyen2017 short-word source trials; no MOABB import or downloads.

Mapping follows the authors' ActiCHamp diagram, independently checked in October
2026. MOABB's yellow connector map omits FCz and mislabels later rows. The EDF
conversion inherits those names, so its column labels are translated explicitly.
One original trial yields one window, avoiding overlap between examples.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

CHANNELS = ["F3", "Fz", "FC3", "C3", "Cz", "CP3", "P3", "T7"]
CLASSES = ["out", "in", "up"]
SOURCE_KEY = "eeg_data_wrt_task_rep_no_eog_256Hz_last_beep"
SAMPLE_RATE = 256
CHANNEL_MAPPING_VERSION = "horc_actichamp_primary_v2"
CHANNEL_MAP_SOURCE = "https://horc-lab.github.io/publication/ (channel note and linked ActiCHamp diagram)"
# Historical conversion names, retained ONLY to locate numerical EDF columns.
LEGACY_CONVERSION_CHANNELS = [
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9",
    "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8",
    "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4",
    "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "C1",
    "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8",
    "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6",
    "AF8", "AF4", "F2", "Iz",
]
SOURCE_CHANNELS = LEGACY_CONVERSION_CHANNELS[:32] + [
    "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz",
    "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3",
    "POz", "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8",
    "C6", "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]


def extract_trials(cells, duration_seconds=4.0):
    """Return (trials, 8, samples), class indices, and original repetition IDs."""
    if not np.isfinite(duration_seconds) or not 0 < duration_seconds <= 5:
        raise ValueError("Choose a finite window duration in (0, 5] seconds.")
    cells = np.asarray(cells, dtype=object)
    if cells.ndim != 2 or cells.shape[0] != len(CLASSES) or cells.shape[1] < 1:
        raise ValueError("Expected a (3, original_repetitions) MATLAB cell array.")
    length = int(round(SAMPLE_RATE * duration_seconds))
    if length < 2:
        raise ValueError("Window must contain at least two source samples.")
    indices = [SOURCE_CHANNELS.index(name) for name in CHANNELS]
    windows, labels, repetitions = [], [], []
    for class_index in range(len(CLASSES)):
        for repetition in range(cells.shape[1]):
            trial = np.asarray(cells[class_index, repetition])
            if trial.ndim != 2 or trial.shape[0] not in (64, 80) or trial.shape[1] != 1280:
                raise ValueError(f"Expected a 64/80 channel, 1280 sample source trial; got {trial.shape}.")
            selected = np.asarray(trial[indices, :length], dtype=np.float32)
            if not np.isfinite(selected).all():
                raise ValueError("Nonfinite source EEG values.")
            windows.append(selected)
            labels.append(class_index)
            repetitions.append(repetition)
    return np.stack(windows), np.asarray(labels, dtype=np.int64), np.asarray(repetitions, dtype=np.int64)


def _read_edf_window(path, start_sample, n_samples, column_labels=None):
    """Read selected calibrated channels for a small audit window, without MNE."""
    with Path(path).open("rb") as handle:
        main = handle.read(256)
        header_bytes, n_records = int(main[184:192]), int(main[236:244])
        record_seconds, n_signals = float(main[244:252]), int(main[252:256])
        fields = {}
        for key, width in [("labels", 16), ("transducer", 80), ("units", 8),
                           ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8),
                           ("prefilter", 80), ("samples", 8), ("reserved", 32)]:
            fields[key] = [handle.read(width).decode("ascii").strip() for _ in range(n_signals)]
        counts = np.asarray(fields["samples"], dtype=int)
        selected = [fields["labels"].index(name) for name in (column_labels or CHANNELS)]
        rates = counts[selected] / record_seconds
        if not np.all(rates == SAMPLE_RATE):
            raise ValueError("EDF channel rates do not match the 256 Hz source contract.")
        per_record = int(counts[selected[0]])
        first, last = start_sample // per_record, (start_sample + n_samples - 1) // per_record
        if first < 0 or last >= n_records:
            raise ValueError("Audit window outside EDF data records.")
        record_width = int(counts.sum())
        handle.seek(header_bytes + first * record_width * 2)
        block = handle.read((last - first + 1) * record_width * 2)
        digital = np.frombuffer(block, dtype="<i2").reshape(last - first + 1, record_width)
        results, tolerances = [], []
        offset_in_records = start_sample - first * per_record
        for index in selected:
            if fields["units"][index] != "uV":
                raise ValueError("Expected converted EDF physical units uV.")
            offset = int(counts[:index].sum())
            values = digital[:, offset:offset + per_record].reshape(-1).astype(np.float64)
            pmin, pmax = float(fields["pmin"][index]), float(fields["pmax"][index])
            dmin, dmax = float(fields["dmin"][index]), float(fields["dmax"][index])
            step = (pmax - pmin) / (dmax - dmin)
            physical = (values - dmin) * step + pmin
            results.append(physical[offset_in_records:offset_in_records + n_samples])
            tolerances.append(max(2 * abs(step), 1e-5))
        return np.stack(results), np.asarray(tolerances)


def audit_subject(data_dir, subject_number, raw, y):
    """Check channel identity and class-row mapping against independent local files."""
    folder = Path(data_dir) / f"sub-{subject_number}" / "ses-0" / "eeg"
    stem = f"sub-{subject_number}_ses-0_task-imagery_run-0"
    with (folder / f"{stem}_channels.tsv").open(encoding="utf-8-sig") as handle:
        channels = {row["name"] for row in csv.DictReader(handle, delimiter="\t")}
    column_labels = [LEGACY_CONVERSION_CHANNELS[SOURCE_CHANNELS.index(name)] for name in CHANNELS]
    if not set(column_labels).issubset(channels):
        raise ValueError("Numerical source columns are absent from local conversion metadata.")
    with (folder / f"{stem}_events.tsv").open(encoding="utf-8-sig") as handle:
        events = list(csv.DictReader(handle, delimiter="\t"))
    checks = []
    for class_index, label in enumerate(CLASSES):
        event = next(row for row in events if row["trial_type"] == label)
        source = raw[np.flatnonzero(y == class_index)[0], :, :512].astype(np.float64)
        # MOABB demeans each two-second derived epoch before EDF conversion.
        expected = source - source.mean(axis=-1, keepdims=True)
        observed, tolerance = _read_edf_window(folder / f"{stem}_eeg.edf", int(event["sample"]), 512, column_labels)
        error = np.max(np.abs(observed - expected), axis=-1)
        # Source extraction is float32; EDF quantization dominates, with a small rounding allowance.
        if not np.all(error <= tolerance + 1e-4):
            raise ValueError(f"Source/EDF channel or class mapping disagrees for subject {subject_number}, {label}: {error}.")
        checks.append({"label": label, "edf_event_value": int(event["value"]),
                       "max_abs_error_uv": float(error.max()), "verified_channels": CHANNELS,
                       "edf_column_labels": column_labels,
                       "mapping_version": CHANNEL_MAPPING_VERSION})
    return checks


def select_source_paths(data_dir, allowed_subjects=None):
    paths = sorted((Path(data_dir) / "sourcedata").glob("sub-*.mat"))
    if allowed_subjects is not None:
        allowed = set(allowed_subjects)
        if not allowed or any(not isinstance(s, str) for s in allowed):
            raise ValueError("Provide explicit canonical subject IDs, e.g. sub-03.")
        paths = [p for p in paths if f"sub-{int(p.stem.split('-')[-1]):02d}" in allowed]
        found = {f"sub-{int(p.stem.split('-')[-1]):02d}" for p in paths}
        if found != allowed:
            raise ValueError(f"Requested subjects unavailable: {sorted(allowed - found)}")
    return paths


def load_dataset(data_dir, duration_seconds=4.0, allowed_subjects=None):
    root = Path(data_dir)
    # Filter before opening, hashing, or loading any source signal.
    paths = select_source_paths(root, allowed_subjects)
    if not paths:
        raise FileNotFoundError("No local original Nguyen2017 short-word MAT files. No download attempted.")
    provenance = json.loads((root / "sourcedata/sourcedata_provenance.json").read_text(encoding="utf-8"))
    expected_hashes = {row["file"]: row["sha256"] for row in provenance["files"]}
    parts, targets, subjects, ids, records = [], [], [], [], []
    for path in paths:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected_hashes.get(path.name) != digest:
            raise ValueError(f"Source checksum does not match local provenance: {path}")
        number = int(path.stem.split("-")[-1])
        payload = loadmat(path, variable_names=[SOURCE_KEY])
        raw, y, repetitions = extract_trials(payload[SOURCE_KEY], duration_seconds)
        checks = audit_subject(root, number, raw, y)
        subject = f"sub-{number:02d}"
        parts.append(raw)
        targets.append(y)
        subjects.extend([subject] * len(y))
        ids.extend([f"{subject}:{CLASSES[int(c)]}:{int(r):03d}" for c, r in zip(y, repetitions)])
        records.append({"file": str(path.resolve()), "sha256": digest, "subject": subject,
                        "original_trials": len(y), "source_shape": list(payload[SOURCE_KEY][0, 0].shape),
                        "edf_mapping_checks": checks})
        print(f"Audited {subject}: {len(y)} original trials; all 8 channels and 3 labels verified.", flush=True)
        del payload
    audit = {"dataset": "NEMAR nm000257 / Nguyen2017 short words", "source_key": SOURCE_KEY,
             "class_names": CLASSES, "channel_names": CHANNELS, "source_sample_rate": SAMPLE_RATE,
             "source_units": "uV", "source_trial_seconds": 5.0, "window_start_seconds": 0.0,
             "window_seconds": duration_seconds, "one_window_per_original_trial": True,
             "derived_edf_event_duration_seconds": 1.5,
             "event_duration_note": "Do not use the derived 1.5s annotation as the original MAT trial duration.",
             "upstream_preprocessing": ["8-70 Hz bandpass", "60 Hz notch", "adaptive EOG removal", "resampled to 256 Hz"],
             "channel_map_source": CHANNEL_MAP_SOURCE,
             "channel_mapping_version": CHANNEL_MAPPING_VERSION,
             "source_channel_indices_zero_based": [SOURCE_CHANNELS.index(name) for name in CHANNELS],
             "conversion_label_warning": "EDF/TSV inherits an upstream yellow-connector naming error. Physical CP3 is source row44 (one-based), stored under EDF label P1. Source row43/EDF CP3 is actually TP7.",
             "subject_80_channel_note": "For 80-channel source trials, use the first 64 as in the upstream loader; selected channels checked against EDF.",
             "files": records}
    return np.concatenate(parts), np.concatenate(targets), np.asarray(subjects), np.asarray(ids), audit
