import json
import unittest

import numpy as np

from eeg_packets import PacketWindowReceiver, decode_packet
from nemar_data import CHANNELS


def packet(sequence, start, count=128, names=None):
    names = list(names or CHANNELS)
    return json.dumps({"protocol_version": 1, "sequence": sequence,
        "first_sample_index": start, "timestamp_us": start * 1000000 // 128,
        "sample_rate_hz": 128, "channel_names": names, "units": "uV",
        "data": [[CHANNELS.index(name)] * count for name in names]})


class FirmwareContractTests(unittest.TestCase):
    def test_physical_channel_reorder(self):
        decoded = decode_packet(packet(0, 0, names=CHANNELS[::-1]))
        np.testing.assert_array_equal(decoded["data"][:, 0], np.arange(8))
        self.assertEqual(decoded["channel_names"], CHANNELS)

    def test_gap_discards_partial_window_and_refills(self):
        receiver = PacketWindowReceiver()
        for index in range(3):
            self.assertIsNone(receiver.push(packet(index, index * 128))["window"])
        self.assertEqual(receiver.push(packet(3, 384))["window"].shape, (8, 512))
        # Lost sequence 4 and samples 512:640 must not be silently joined.
        result = receiver.push(packet(5, 640))
        self.assertTrue(result["gap_reset"])
        self.assertIsNone(result["window"])
        for sequence, start in [(6, 768), (7, 896)]:
            self.assertIsNone(receiver.push(packet(sequence, start))["window"])
        self.assertIsNotNone(receiver.push(packet(8, 1024))["window"])

    def test_invalid_units_values_and_session_rate_rejected(self):
        for key, value in [("units", "counts"), ("sample_rate_hz", 0), ("sequence", True), ("protocol_version", 2)]:
            bad = json.loads(packet(0, 0))
            bad[key] = value
            with self.assertRaises(ValueError):
                decode_packet(json.dumps(bad))
        bad = json.loads(packet(0, 0))
        bad["data"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            decode_packet(json.dumps(bad))
        receiver = PacketWindowReceiver()
        receiver.push(packet(0, 0))
        changed = json.loads(packet(1, 128))
        changed["sample_rate_hz"] = 250
        with self.assertRaises(ValueError):
            receiver.push(json.dumps(changed))


if __name__ == "__main__":
    unittest.main()
