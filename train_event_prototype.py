#!/usr/bin/env python3
"""Offline causal presence/onset/offset prototype and reference-track benchmark."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, resample_poly

from fft_chroma import BINS, FFT_SIZE, HOP, RATE, WINDOW, causal_chroma
from gen_notes import NOTE_NAMES
from gen_performances import targets_at
from train_performances import scores

FRAMES = 16
FEATURE_VERSION = b'events-causal-mel64-chroma12-energy-flux-v1'


def features(audio):
    audio = np.asarray(audio, dtype=np.float32)
    ends = np.arange(HOP, len(audio) + 1, HOP)
    padded = np.pad(audio, (FFT_SIZE - HOP, 0))
    windows = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][:len(ends)]
    magnitude = np.abs(np.fft.rfft(windows * WINDOW, axis=1))
    chroma = np.stack([magnitude[:, BINS == pitch].sum(1) for pitch in range(12)], axis=1)
    chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-12)
    short = windows[:, -1024:]
    power = np.abs(np.fft.rfft(short * np.hanning(1024), axis=1)) ** 2 / 1024**2
    bank = librosa.filters.mel(sr=RATE, n_fft=1024, n_mels=64, fmin=65, fmax=7000)
    mel = np.clip((10 * np.log10(power @ bank.T + 1e-12) + 100) / 100, 0, 1)
    energy = np.clip((20 * np.log10(np.sqrt(np.mean(short**2, axis=1)) + 1e-9) + 100) / 100, 0, 1)
    flux = np.maximum(np.diff(mel, axis=0, prepend=mel[:1]), 0).mean(1) * 10
    return ends, np.concatenate([chroma, mel, energy[:, None], flux[:, None]], axis=1).astype(np.float32)


def event_lists(events, duration):
    onsets, offsets = [], []
    for event in events:
        pitch = event['midi'] % 12
        onsets.append((event['start_s'], pitch))
        onsets.extend((time, pitch) for time in event.get('picks_s', [])
                      if event['start_s'] + .03 < time < event['end_s'])
    for pitch in range(12):
        intervals = sorted((event['start_s'], event['end_s']) for event in events if event['midi'] % 12 == pitch)
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + 1e-8:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        offsets.extend((end, pitch) for _, end in merged if end < duration - .02)
    return sorted(set(onsets)), sorted(set(offsets))


def targets(events, ends, duration, include_offsets=True):
    result = np.zeros((len(ends), 36 if include_offsets else 24), dtype=np.float32)
    result[:, :12] = targets_at(events, ends)
    times = (ends - 1) / RATE
    onsets, offsets = event_lists(events, duration)
    event_heads = [(12, onsets)] + ([(24, offsets)] if include_offsets else [])
    for base, points in event_heads:
        for time, pitch in points:
            age = times - time
            pulse = (age >= 0) & (age < .06)
            result[pulse, base + pitch] = 1
    return result


def histories(values):
    padded = np.pad(values, ((FRAMES - 1, 0), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, FRAMES, axis=0).transpose(0, 2, 1)[..., None]


def pick_events(probabilities, times, threshold, distance=4):
    result = []
    for pitch in range(probabilities.shape[1]):
        padded = np.r_[0, probabilities[:, pitch], 0]
        peaks, _ = find_peaks(padded, height=threshold, distance=distance)
        result.extend((float(times[index - 1]), pitch) for index in peaks)
    return sorted(result)


def match_events(expected, predicted, tolerance):
    errors, missed, extra = [], 0, 0
    for pitch in sorted({pitch for _, pitch in expected} | {pitch for _, pitch in predicted}):
        truth = np.array([time for time, note in expected if note == pitch])
        guesses = np.array([time for time, note in predicted if note == pitch])
        if not len(truth) or not len(guesses):
            missed += len(truth)
            extra += len(guesses)
            continue
        distance = np.abs(truth[:, None] - guesses[None, :])
        cost = np.where(distance <= tolerance + 1e-9, distance, 1e6)
        rows, columns = linear_sum_assignment(cost)
        valid = cost[rows, columns] < 1e6
        errors.extend((guesses[columns[valid]] - truth[rows[valid]]).tolist())
        missed += len(truth) - int(valid.sum())
        extra += len(guesses) - int(valid.sum())
    count = len(errors)
    precision, recall = count / max(count + extra, 1), count / max(count + missed, 1)
    return {'matched': count, 'missed': missed, 'extra': extra, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / max(precision + recall, 1e-12),
            'median_error_ms': float(np.median(errors) * 1000) if errors else None,
            'median_absolute_error_ms': float(np.median(np.abs(errors)) * 1000) if errors else None}


def decode(probabilities, times, thresholds, duration, onset_distance=4):
    onsets = pick_events(probabilities[:, 12:24], times, thresholds[1], onset_distance)
    offsets = pick_events(probabilities[:, 24:], times, thresholds[2]) if probabilities.shape[1] == 36 else []
    onset_grid = {(int(round(time * RATE / HOP)), pitch) for time, pitch in onsets}
    offset_grid = {(int(round(time * RATE / HOP)), pitch) for time, pitch in offsets}
    active, absence, notes, state = {}, np.zeros(12, int), [], np.zeros((len(times), 12), bool)
    for index, time in enumerate(times):
        grid = int(round(time * RATE / HOP))
        for pitch in range(12):
            if (grid, pitch) in onset_grid:
                if pitch in active:
                    notes.append((active.pop(pitch), float(time), pitch, False))
                active[pitch] = float(time)
                absence[pitch] = 0
            elif pitch in active:
                absence[pitch] = absence[pitch] + 1 if probabilities[index, pitch] < thresholds[0] else 0
                if (grid, pitch) in offset_grid or absence[pitch] >= 3:
                    notes.append((active.pop(pitch), float(time), pitch, False))
            state[index, pitch] = pitch in active
    notes.extend((start, duration, pitch, True) for pitch, start in active.items())
    return sorted(notes), state


def read_reference(path, duration):
    active, intervals, onsets = {}, [], []
    for row in csv.DictReader(path.open()):
        time, voice = float(row['time_s']), row['voice']
        pitch = NOTE_NAMES.index(row['pitch_class'])
        if row['event'] == 'on':
            active[voice] = (time, pitch)
            onsets.append((time, pitch))
        elif row['event'] == 'repick':
            onsets.append((time, pitch))
        else:
            start, note = active.pop(voice)
            intervals.append({'start_s': start, 'end_s': time, 'midi': note})
    if active:
        raise ValueError('Reference has unclosed voices')
    return intervals, onsets, event_lists(intervals, duration)[1]


class WindowBatches:
    def __init__(self, sequences, split, batch_size=128, include_offsets=True):
        self.sequences = [sequence for sequence in sequences if sequence['split'] == split]
        self.batch_size = batch_size
        self.labels = [targets(sequence['metadata']['events'], sequence['ends'],
                               sequence['metadata']['duration_s'], include_offsets) for sequence in self.sequences]
        self.locations = np.concatenate([np.column_stack([np.full(sequence['valid'].sum(), number),
            np.flatnonzero(sequence['valid'])]) for number, sequence in enumerate(self.sequences)]).astype(np.int32)

    def batch(self, indices):
        inputs, labels = [], []
        for number, frame in self.locations[indices]:
            values = self.sequences[number]['values']
            history = values[max(0, frame - FRAMES + 1):frame + 1]
            inputs.append(np.pad(history, ((FRAMES - len(history), 0), (0, 0))))
            labels.append(self.labels[number][frame])
        return np.asarray(inputs, dtype=np.float32)[..., None], np.asarray(labels, dtype=np.float32)

    def iterate(self, seed=None):
        rng = np.random.default_rng(seed)
        while True:
            order = rng.permutation(len(self.locations)) if seed is not None else np.arange(len(self.locations))
            for start in range(0, len(order), self.batch_size):
                yield self.batch(order[start:start + self.batch_size])
            if seed is None:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('recordings/targeted_mixed_20261026'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/pitch_onset_20261026'))
    parser.add_argument('--reference', type=Path, default=Path('recordings/realchords/pickup_long/referenceTrack.wav'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--steps-per-epoch', type=int, default=1333)
    parser.add_argument('--tune-peak-spacing', action='store_true')
    parser.add_argument('--include-offsets', action='store_true', help='legacy three-head experiment; disabled by default')
    args = parser.parse_args()
    head_names = ['presence', 'onset'] + (['offset'] if args.include_offsets else [])
    output_count = 12 * len(head_names)
    import tensorflow as tf
    import train_notes_cnn as trainer
    trainer.tf = tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    reference_hash = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    manifest = list(csv.DictReader((args.dataset / 'performances.csv').open()))
    if reference_hash in {row['wav_sha256'] for row in manifest}:
        raise ValueError('Reference leaked into training manifest')
    sequences = []
    cache_dir = args.cache_dir or args.out / 'features'
    cache_dir.mkdir(parents=True, exist_ok=True)
    for row in manifest:
        if row.get('domain') not in ('synthetic', 'sampled'):
            continue
        annotation = args.dataset / row['annotation']
        metadata = json.loads(annotation.read_text())
        fingerprint = hashlib.sha256(annotation.read_bytes() + row['wav_sha256'].encode() + FEATURE_VERSION).hexdigest()
        cache = cache_dir / f'{row["id"]}-{fingerprint}.npz'
        if cache.exists():
            with np.load(cache) as saved:
                ends, values = saved['ends'], saved['values']
        else:
            path = args.dataset / row['wav']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['wav_sha256']:
                raise ValueError(f'Changed training audio: {path}')
            audio, rate = sf.read(path, dtype='float32')
            if rate != RATE or audio.ndim != 1:
                raise ValueError(f'Unexpected training audio format: {path}')
            ends, values = features(audio)
            np.savez_compressed(cache, ends=ends, values=values)
        times = (ends - 1) / RATE
        valid = np.ones(len(ends), bool)
        if 'valid_intervals' in metadata:
            valid[:] = False
            for start, end in metadata['valid_intervals']:
                valid |= (times >= start) & (times < end)
        sequences.append({**row, 'values': values, 'ends': ends, 'valid': valid, 'metadata': metadata})
    print('Prepared sequences:', len(sequences), flush=True)

    model_path = args.out / 'events_int8.tflite'
    if not args.evaluate_only:
        if model_path.exists():
            raise ValueError('Model exists; choose a new output or --evaluate-only')
        train_batches = WindowBatches(sequences, 'train', include_offsets=args.include_offsets)
        validation_batches = WindowBatches(sequences, 'validation', include_offsets=args.include_offsets)
        feature_count = sequences[0]['values'].shape[1]
        signature = (tf.TensorSpec((None, FRAMES, feature_count, 1), tf.float32),
                 tf.TensorSpec((None, output_count), tf.float32))
        train_data = tf.data.Dataset.from_generator(lambda: train_batches.iterate(args.seed),
                                output_signature=signature).prefetch(1)
        validation_data = tf.data.Dataset.from_generator(lambda: validation_batches.iterate(),
                                 output_signature=signature).prefetch(1)
        inputs = tf.keras.Input((FRAMES, feature_count, 1))
        hidden = inputs
        for filters in (8, 16, 24):
            hidden = tf.keras.layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(hidden)
            hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
        hidden = tf.keras.layers.Flatten()(hidden)
        heads = [tf.keras.layers.Dense(12, name=name)(hidden) for name in head_names]
        model = tf.keras.Model(inputs, tf.keras.layers.Concatenate()(heads))

        def loss(truth, logits):
            positive = tf.constant(([2.] * 12 + [12.] * 12 + [8.] * 12)[:output_count])
            weight = tf.constant(([1.] * 12 + [2.] * 12 + [.7] * 12)[:output_count])
            return tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(truth, logits, positive) * weight, axis=-1)

        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
        print('Full-grid training windows:', len(train_batches.locations),
                            'validation:', len(validation_batches.locations), flush=True)
        callbacks = [tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, factor=.5),
                                         tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)]
        history = model.fit(train_data, validation_data=validation_data,
                                                        steps_per_epoch=args.steps_per_epoch, epochs=args.epochs,
                            validation_steps=(len(validation_batches.locations) + 127) // 128,
                                                        verbose=2, callbacks=callbacks)
        model.save(args.out / 'events_float.keras')
        (args.out / 'history.json').write_text(json.dumps(history.history, indent=2))
        converter = trainer.converter_for_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        calibration = train_batches.batch(np.random.default_rng(args.seed).choice(
            len(train_batches.locations), min(500, len(train_batches.locations)), replace=False))[0]
        converter.representative_dataset = lambda: ([sample[None]] for sample in calibration)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        model_path.write_bytes(converter.convert())
        (args.out / 'training_config.json').write_text(json.dumps({
            'seed': args.seed, 'epochs_requested': args.epochs, 'batch_size': 128,
            'steps_per_epoch': args.steps_per_epoch, 'sampling_hop_ms': HOP / RATE * 1000,
            'train_windows': len(train_batches.locations), 'validation_windows': len(validation_batches.locations),
            'dataset': str(args.dataset), 'streaming': True, 'heads': head_names,
            'output_count': output_count, 'offset_supervision': args.include_offsets}, indent=2))

    validation = []
    for sequence in sequences:
        if sequence['split'] == 'validation':
            probabilities = trainer.sigmoid(trainer.tflite_logits(model_path, histories(sequence['values']))[0])
            times = (sequence['ends'] - 1) / RATE
            validation.append((sequence, times, probabilities))
    thresholds = []
    onset_distance = 4
    for head in range(len(head_names)):
        candidates = []
        for threshold, distance in ((threshold, distance) for threshold in np.arange(.2, .81, .1)
                       for distance in ((2, 3, 4) if head == 1 and args.tune_peak_spacing else (4,))):
            if head == 0:
                truth = np.concatenate([targets_at(seq['metadata']['events'], seq['ends'])[seq['valid']]
                                        for seq, _, _ in validation])
                predicted = np.concatenate([prob[seq['valid'], :12] >= threshold for seq, _, prob in validation])
                value = scores(truth, predicted)['f1']
            else:
                matched = missed = extra = 0
                for sequence, times, probability in validation:
                    expected = event_lists(sequence['metadata']['events'], sequence['metadata']['duration_s'])[head - 1]
                    predicted = pick_events(probability[:, head * 12:(head + 1) * 12], times, threshold, distance)
                    metric = match_events(expected, predicted, .1)
                    matched += metric['matched']; missed += metric['missed']; extra += metric['extra']
                value = 2 * matched / max(2 * matched + missed + extra, 1)
            candidates.append((value, float(threshold), distance))
        thresholds.append(max(candidates)[1])
        if head == 1:
            onset_distance = max(candidates)[2]
    (args.out / 'postprocess.json').write_text(json.dumps({'thresholds': thresholds, 'frames': FRAMES,
        'feature_version': FEATURE_VERSION.decode(), 'seed': args.seed, 'onset_distance_frames': onset_distance,
        'heads': head_names, 'output_count': output_count, 'offset_supervision': args.include_offsets,
        'selection': 'int8 validation presence F1 and one-to-one event F1 at 100 ms; reference never used'}, indent=2))
    audio, rate = sf.read(args.reference, always_2d=True)
    audio = resample_poly(audio.mean(1), RATE // np.gcd(rate, RATE), rate // np.gcd(rate, RATE))
    ends, values = features(audio)
    times = (ends - 1) / RATE
    probabilities = trainer.sigmoid(trainer.tflite_logits(model_path, histories(values))[0])
    if probabilities.shape[1] != output_count:
        raise ValueError('Model output count differs from selected heads; use --include-offsets for legacy models')
    duration = len(audio) / RATE
    events, expected_onsets, expected_offsets = read_reference(args.reference.with_suffix('.events.csv'), duration)
    truth = targets_at(events, ends)
    notes, decoded = decode(probabilities, times, thresholds, duration, onset_distance)
    raw_onsets = pick_events(probabilities[:, 12:24], times, thresholds[1], onset_distance)
    raw_offsets = pick_events(probabilities[:, 24:], times, thresholds[2]) if args.include_offsets else []
    decoded_onsets = [(start, pitch) for start, _, pitch, _ in notes]
    decoded_offsets = event_lists([{'start_s': start, 'end_s': end, 'midi': pitch}
                                  for start, end, pitch, _ in notes], duration)[1]
    report = {'reference_sha256': reference_hash, 'annotation_sha256': hashlib.sha256(
        args.reference.with_suffix('.events.csv').read_bytes()).hexdigest(),
        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'dataset_manifest_sha256': hashlib.sha256((args.dataset / 'performances.csv').read_bytes()).hexdigest(),
        'duration_s': duration, 'thresholds': thresholds, 'heads': head_names,
        'offset_supervision': args.include_offsets,
        'raw_presence': scores(truth, probabilities[:, :12] >= thresholds[0]),
        'decoded_presence': scores(truth, decoded), 'expected_onsets': len(expected_onsets),
        'expected_pitch_class_offsets': len(expected_offsets), 'raw_events': {}, 'decoded_events': {},
        'baseline_presence_common_interval': {},
        'event_times': {'expected_onsets': expected_onsets, 'expected_offsets': expected_offsets,
                'raw_onsets': raw_onsets, 'raw_offsets': raw_offsets,
                'decoded_onsets': decoded_onsets, 'decoded_offsets': decoded_offsets}}
    for name, onsets, offsets in [('raw_events', raw_onsets, raw_offsets),
                                 ('decoded_events', decoded_onsets, decoded_offsets)]:
        for tolerance in (.05, .1):
            report[name][str(tolerance)] = {'onset': match_events(expected_onsets, onsets, tolerance)}
            if name == 'decoded_events' or args.include_offsets:
                report[name][str(tolerance)]['offset'] = match_events(expected_offsets, offsets, tolerance)
    common = ends >= round(.4 * RATE)
    report['baseline_presence_common_interval']['prototype'] = scores(truth[common], probabilities[common, :12] >= thresholds[0])
    for name in ('sequences_20261022', 'sustained_candidates_v2_20261022', 'sampled_candidates_20261023'):
        root = Path('artifacts') / name / 'frames_8'
        post = json.loads((root / 'postprocess.json').read_text())
        old_ends, old_features = causal_chroma(audio)
        tensors = np.stack([old_features[index - 7:index + 1] for index in range(7, len(old_ends))])
        old_prob = trainer.sigmoid(trainer.tflite_logits(root / 'note_cnn_int8.tflite', tensors)[0])
        report['baseline_presence_common_interval'][name] = scores(targets_at(events, old_ends[7:]), old_prob >= post['probability_threshold'])
    for name, state in [('raw', probabilities[:, :12] >= thresholds[0]), ('decoded', decoded)]:
        changes = np.abs(np.diff(state.astype(int), axis=0)).sum()
        true_changes = np.abs(np.diff(truth.astype(int), axis=0)).sum()
        edge_metrics = []
        for direction in (1, -1):
            predicted_edges, true_edges = [], []
            for pitch in range(12):
                predicted_edges.extend((float(time), pitch) for time in times[1:][
                    np.diff(state[:, pitch].astype(int)) == direction])
                true_edges.extend((float(time), pitch) for time in times[1:][
                    np.diff(truth[:, pitch].astype(int)) == direction])
            edge_metrics.append(match_events(true_edges, predicted_edges, .1))
        silent = ~truth.any(1)
        report[name + '_state_diagnostics'] = {'transitions': int(changes), 'reference_transitions': int(true_changes),
            'unmatched_transitions_per_minute': float(sum(metric['extra'] for metric in edge_metrics) * 60 / duration),
            'missed_transitions': sum(metric['missed'] for metric in edge_metrics),
            'silence_false_note_seconds': float(state[silent].any(1).sum() * HOP / RATE)}
    (args.out / 'reference_scores.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.out / 'reference_predictions.npz', times=times, probabilities=probabilities, truth=truth)
    with (args.out / 'reference_decoded.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['start_s', 'end_s', 'pitch_class', 'track_end_censored'])
        writer.writerows((start, end, NOTE_NAMES[pitch], censored) for start, end, pitch, censored in notes)
    import pretty_midi
    from gen_chords import find_soundfont, render_midi
    import tempfile
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(27)
    for start, end, pitch, _ in notes:
        if end > start:
            instrument.notes.append(pretty_midi.Note(90, 48 + pitch, start, end))
    midi.instruments.append(instrument)
    midi.write(str(args.out / 'reference_decoded.mid'))
    with tempfile.TemporaryDirectory() as temporary:
        rendered, render_rate = render_midi(midi, find_soundfont(None), 44100, .35, temporary)
    sf.write(args.out / 'reference_decoded.wav', rendered, render_rate)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()