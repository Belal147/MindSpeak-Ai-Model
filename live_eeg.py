"""Explicit BrainFlow streaming, or offline replay for testing the live window path.

No device is selected automatically. Channel names describe the physical electrode
order, not the board's generic EEG channel numbers. No predictions are treated as
an idle/rest detector: the model is a closed-set word classifier.
"""
from __future__ import annotations
import argparse
import json
from time import sleep

import numpy as np
from eeg_pipeline import Predictor


class WindowBuffer:
    def __init__(self, channels, sample_rate, duration, hop_seconds=.5):
        if channels < 1 or sample_rate <= 0 or duration <= 0 or hop_seconds <= 0:
            raise ValueError("Buffer dimensions and timing must be positive.")
        self.n_samples = int(round(sample_rate*duration))
        self.hop = max(1, int(round(sample_rate*hop_seconds)))
        self.data = np.empty((channels, 0), dtype=np.float32)
        self.total = 0
        self.next_end = self.n_samples

    def push(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[0] != self.data.shape[0] or not np.isfinite(chunk).all():
            raise ValueError("Chunk must have matching channels and finite values.")
        if chunk.shape[-1] == 0:
            return None
        self.total += chunk.shape[-1]
        self.data = np.concatenate((self.data, chunk), axis=-1)[:, -self.n_samples:]
        if self.data.shape[-1] < self.n_samples or self.total < self.next_end:
            return None
        # Latest complete window only. Do not create an ever-growing prediction queue.
        self.next_end = self.total + self.hop
        return self.data.copy()

    def reset(self):
        self.data = self.data[:, :0]
        self.total = 0
        self.next_end = self.n_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--board-id', type=int, help='BrainFlow board ID for your actual hardware')
    source.add_argument('--replay', help='NPZ with data, sample_rate, channel_names; acquisition simulation only')
    parser.add_argument('--serial-port', default='')
    parser.add_argument('--ip-address', default='')
    parser.add_argument('--ip-port', type=int, default=0)
    parser.add_argument('--channels', nargs='+', help='Physical electrode names in board EEG-row order')
    parser.add_argument('--hop-seconds', type=float, default=.5)
    parser.add_argument('--max-predictions', type=int, default=0, help='0 means run until stopped')
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='cpu')
    args = parser.parse_args()
    if args.hop_seconds <= 0 or args.max_predictions < 0:
        parser.error('hop-seconds must be positive and max-predictions nonnegative')
    predictor = Predictor(args.checkpoint, args.device)
    emitted = 0
    def emit(window, rate, names):
        nonlocal emitted
        result = predictor.predict(window, rate, names)
        result['closed_set_only'] = True
        print(json.dumps(result), flush=True)
        emitted += 1
        return args.max_predictions > 0 and emitted >= args.max_predictions
    if args.replay:
        with np.load(args.replay, allow_pickle=False) as archive:
            data = archive['data']
            rate = float(archive['sample_rate'].item())
            names = archive['channel_names'].tolist()
        if data.ndim != 2 or data.shape[0] != len(names):
            raise ValueError('Replay must be (channels, samples) with matching names.')
        buffer = WindowBuffer(len(names), rate, predictor.config.duration_seconds, args.hop_seconds)
        # Seed the first complete window, then advance one hop at a time.
        for end in range(buffer.n_samples, data.shape[-1]+1, buffer.hop):
            start = 0 if end == buffer.n_samples else end-buffer.hop
            window = buffer.push(data[:, start:end])
            if window is not None and emit(window, rate, names):
                break
        return
    try:
        from brainflow.board_shim import BoardShim, BrainFlowInputParams
    except ImportError as exc:
        raise SystemExit('Hardware streaming requires the optional brainflow package; see requirements-live.txt.') from exc
    if not args.channels or not set(predictor.channel_names).issubset(args.channels):
        parser.error('--channels must name the actual electrodes, including all checkpoint channels')
    params = BrainFlowInputParams()
    params.serial_port, params.ip_address, params.ip_port = args.serial_port, args.ip_address, args.ip_port
    board = BoardShim(args.board_id, params)
    rate = float(BoardShim.get_sampling_rate(args.board_id))
    eeg_rows = BoardShim.get_eeg_channels(args.board_id)
    timestamp_row = BoardShim.get_timestamp_channel(args.board_id)
    if len(eeg_rows) != len(args.channels) or len(set(args.channels)) != len(args.channels):
        parser.error('Provide one unique physical electrode name per board EEG row, in acquisition order')
    buffer = WindowBuffer(len(eeg_rows), rate, predictor.config.duration_seconds, args.hop_seconds)
    streaming = False
    previous_time = None
    try:
        board.prepare_session()
        board.start_stream()
        streaming = True
        print(json.dumps({'status':'streaming', 'sample_rate':rate, 'window_seconds':predictor.config.duration_seconds,
                          'note':'Word predictions only; idle/rest recognition is not trained.'}), flush=True)
        while True:
            chunk = board.get_board_data()  # Drain new samples; do not read duplicates.
            if chunk.shape[-1] == 0:
                sleep(.02)
                continue
            times = chunk[timestamp_row]
            differences = np.diff(times if previous_time is None else np.r_[previous_time, times])
            if not np.isfinite(times).all():
                buffer.reset()
                previous_time = None
                print(json.dumps({'status':'invalid_timestamps', 'action':'chunk discarded'}), flush=True)
                continue
            bad = np.flatnonzero((differences <= 0) | (differences > 2.5/rate))
            if len(bad):
                # Drop samples through the last discontinuity, then refill a full window.
                cut = int(bad[-1] + (1 if previous_time is None else 0))
                buffer.reset()
                chunk = chunk[:, cut:]
                print(json.dumps({'status':'timestamp_gap', 'action':'buffer reset'}), flush=True)
            previous_time = float(times[-1])
            if chunk.shape[-1]:
                window = buffer.push(chunk[eeg_rows])
                if window is not None and emit(window, rate, args.channels):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if streaming:
            board.stop_stream()
        if board.is_prepared():
            board.release_session()


if __name__ == '__main__':
    main()
