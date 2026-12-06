"""Reference JSON-lines packet validation for the PROPOSED firmware contract.

Pure software adapter only: no serial driver, hardware connection or ADC conversion.
"""
from __future__ import annotations

import json
import math

import numpy as np

from live_eeg import WindowBuffer
from nemar_data import CHANNELS


def _integer(value, name, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be a nonnegative integer" + (f" <= {maximum}." if maximum is not None else "."))
    return value


def decode_packet(line):
    if not isinstance(line, (str, bytes)) or len(line) > 65536:
        raise ValueError("Expected one JSON packet of at most 64 KiB.")
    try:
        packet = json.loads(line)
        if not isinstance(packet, dict):
            raise ValueError("Packet must be an object.")
        if _integer(packet["protocol_version"], "protocol_version") != 1:
            raise ValueError("Unsupported firmware protocol version.")
        _integer(packet["sequence"], "sequence", 2**32 - 1)
        _integer(packet["first_sample_index"], "first_sample_index")
        _integer(packet["timestamp_us"], "timestamp_us")
        rate = packet["sample_rate_hz"]
        if isinstance(rate, bool) or not isinstance(rate, (float, int)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("sample_rate_hz must be positive and finite.")
        names = packet["channel_names"]
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("channel_names must be a string list.")
        if len(names) != len(CHANNELS) or set(names) != set(CHANNELS):
            raise ValueError("Expected the eight agreed physical electrodes without duplicates.")
        if packet["units"] != "uV":
            raise ValueError("The reference adapter requires calibrated microvolts, not raw ADC counts.")
        data = np.asarray(packet["data"])
        if data.ndim != 2 or data.shape[0] != len(names) or not 1 <= data.shape[-1] <= 256:
            raise ValueError("data must be eight channels by 1..256 samples.")
        if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
            raise ValueError("EEG values must be finite numbers.")
        packet["data"] = data[[names.index(name) for name in CHANNELS]].astype(np.float32)
        if not np.isfinite(packet["data"]).all():
            raise ValueError("EEG values exceed float32 range.")
        packet["channel_names"] = list(CHANNELS)
        return packet
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Malformed EEG packet: {error}") from error


class PacketWindowReceiver:
    """Convert validated contiguous packets into complete windows; reset on gaps."""
    def __init__(self, duration_seconds=4., hop_seconds=.5):
        self.duration, self.hop = duration_seconds, hop_seconds
        self.buffer = None
        self.rate = None
        self.expected_sequence = self.expected_sample = self.previous_timestamp = None

    def push(self, line):
        packet = decode_packet(line)
        rate = float(packet["sample_rate_hz"])
        if self.buffer is None:
            self.rate = rate
            self.buffer = WindowBuffer(len(CHANNELS), rate, self.duration, self.hop)
        if rate != self.rate:
            raise ValueError("Sampling rate changed during the session; start a new receiver/session.")
        gap = self.expected_sample is not None and (
            packet["first_sample_index"] != self.expected_sample
            or packet["sequence"] != self.expected_sequence
            or packet["timestamp_us"] <= self.previous_timestamp)
        if gap:
            self.buffer.reset()
        count = packet["data"].shape[-1]
        self.expected_sample = packet["first_sample_index"] + count
        self.expected_sequence = (packet["sequence"] + 1) % 2**32
        self.previous_timestamp = packet["timestamp_us"]
        return {"window": self.buffer.push(packet["data"]), "gap_reset": bool(gap),
                "sample_rate": rate, "channel_names": list(CHANNELS)}
