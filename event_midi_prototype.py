#!/usr/bin/env python3
"""Causal onset-gated absolute-pitch MIDI prototype, evaluated entirely offline."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from train_event_prototype import match_events

RATE = 16000
HOP = 64
PRE = .100
MIN_NOTE = 40
MAX_NOTE = 75
NOTES = MAX_NOTE - MIN_NOTE + 1
GROUP = .010
WINDOWS = (24, 36, 48, 72, 96)


def spectral_frames(audio):
    audio = np.asarray(audio, np.float32)
    count = len(audio) // HOP
    padded = np.pad(audio, (512 - HOP, 0))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 512)[::HOP][:count]
    power = np.abs(np.fft.rfft(frames * np.hanning(512), n=2048, axis=1)) ** 2 / 512**2
    positions = np.geomspace(55, 7000, 96) / (RATE / 2048)
    lower = positions.astype(int)
    fraction = positions - lower
    bands = power[:, lower] * (1 - fraction) + power[:, lower + 1] * fraction
    log_bands = np.clip((10 * np.log10(bands + 1e-12) + 100) / 100, 0, 1)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    energy = np.clip((20 * np.log10(rms + 1e-12) + 100) / 100, 0, 1)
    return np.column_stack([log_bands, energy]).astype(np.float32)


def event_features(audio, onset, post_ms):
    start = round((onset - PRE) * RATE)
    stop = round((onset + post_ms / 1000) * RATE)
    if stop > len(audio):
        raise ValueError('Requested event is not yet available in the causal buffer')
    clip = np.asarray(audio[max(0, start):stop], np.float32)
    if start < 0:
        clip = np.pad(clip, (-start, 0))
    levels = spectral_frames(clip)
    relative = np.arange(1, len(levels) + 1) * HOP / RATE - PRE
    baseline = levels[relative <= -.012].mean(0)
    difference = np.clip(.5 + (levels - baseline), 0, 1)
    marker = np.broadcast_to((relative >= 0)[:, None], levels.shape).astype(np.float32)
    features = np.stack([levels, difference, marker], axis=-1)
    if len(features) % 2:
        features = np.concatenate([features, features[-1:]])
    return features.reshape(-1, 2, features.shape[1], 3).mean(1)


def detect_onsets(audio, threshold):
    levels = spectral_frames(audio)
    flux = np.maximum(np.diff(levels[:, :96], axis=0, prepend=levels[:1, :96]), 0).mean(1)
    scores = np.zeros(len(flux))
    for index in range(1, len(flux)):
        history = flux[max(0, index - 50):index]
        median = np.median(history)
        scale = max(float(np.median(np.abs(history - median))) * 1.4826, .002)
        scores[index] = (flux[index] - median) / scale
    result = []
    for index in range(2, len(scores)):
        peak = index - 1
        if (scores[peak] >= threshold and scores[peak] > scores[peak - 1]
                and scores[peak] >= scores[index] and levels[peak, -1] > .3):
            onset = max(0., (peak + 1) * HOP / RATE - .012)
            available = (index + 1) * HOP / RATE
            if not result or onset - result[-1][0] >= .016:
                result.append((onset, available))
    return result


def groups_from_events(events, max_group_s=GROUP):
    if not 0 < max_group_s <= GROUP:
        raise ValueError('Attack groups may span at most 10 ms')
    picks = []
    for event in events:
        picks.append((float(event.get('onset_s', event['start_s'])), int(event['midi'])))
        picks.extend((float(time), int(event['midi'])) for time in event.get('picks_s', [])
                     if event['start_s'] + .03 < time < event['end_s'])
    groups = []
    for time, pitch in sorted(set(picks)):
        if groups and time - groups[-1][0] < max_group_s - 1e-9:
            groups[-1][1].add(pitch)
        else:
            groups.append((time, {pitch}))
    return groups


def fixed_notes(events, duration=1.):
    notes, active = [], {}
    for time, pitch in sorted({(float(time), int(pitch)) for time, pitch in events}):
        if pitch in active:
            start = active.pop(pitch)
            notes.append((start, min(time, start + duration), pitch))
        active[pitch] = time
    notes.extend((start, start + duration, pitch) for pitch, start in active.items())
    return sorted(notes)


def reference_groups(path):
    events = []
    for row in csv.DictReader(path.open()):
        if row['event'] in ('on', 'repick'):
            events.append({'start_s': float(row['time_s']), 'midi': int(row['midi'])})
    return groups_from_events(events)


def flatten_groups(groups):
    return [(time, pitch) for time, pitches in groups for pitch in sorted(pitches)]


def evaluate_groups(groups, probabilities, threshold, available, post_ms):
    events, latency = [], []
    for (time, _), probability, ready in zip(groups, probabilities, available):
        for index in np.flatnonzero(probability >= threshold):
            events.append((time, int(index + MIN_NOTE)))
            latency.append((max(ready, time + post_ms / 1000) - time) * 1000)
    return events, latency


def make_examples(sequence, seed, detector_threshold):
    rng = np.random.default_rng(seed)
    audio, metadata = sequence['audio'], sequence['metadata']
    groups = groups_from_events(metadata['events'])
    examples = []
    for time, pitches in groups:
        candidate = max(0, time + rng.uniform(-.008, .008))
        if candidate + .096 <= len(audio) / RATE:
            examples.append((candidate, pitches))
    positive_times = np.array([time for time, _ in groups])
    candidates = sequence['candidates'] if 'candidates' in sequence else detect_onsets(audio, detector_threshold)
    negatives = [time for time, _ in candidates]
    negatives.extend(float(event['end_s']) for event in metadata['events'])
    negatives.extend(rng.uniform(.1, max(.101, len(audio) / RATE - .1), len(groups)).tolist())
    rng.shuffle(negatives)
    negative_count = 0
    for time in negatives:
        if time + .096 > len(audio) / RATE or (len(positive_times) and np.min(abs(positive_times - time)) < .12):
            continue
        examples.append((time, set()))
        negative_count += 1
        if negative_count >= len(groups):
            break
    return examples


def read_sequences(dataset):
    rows = list(csv.DictReader((dataset / 'performances.csv').open()))
    result = []
    for row in rows:
        path = dataset / row['wav']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['wav_sha256']:
            raise ValueError(f'Audio hash mismatch: {path}')
        audio, rate = sf.read(path, dtype='float32')
        if rate != RATE or audio.ndim != 1:
            raise ValueError(f'Expected mono 16 kHz: {path}')
        metadata = json.loads((dataset / row['annotation']).read_text())
        if any(not MIN_NOTE <= event['midi'] <= MAX_NOTE for event in metadata['events']):
            raise ValueError('Dataset contains notes outside the selected output range')
        result.append({**row, 'audio': audio, 'metadata': metadata})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('recordings/sparse_dynamic_20261026'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/event_midi_20261026'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--windows', type=int, nargs='+', default=list(WINDOWS))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose a new output directory to preserve previous experiments')
    import tensorflow as tf
    import train_notes_cnn as trainer
    trainer.tf = tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    args.out.mkdir(parents=True)
    reference = Path('recordings/realchords/pickup_long/referenceTrack.wav')
    annotation = reference.with_suffix('.absolute.events.csv')
    reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    sequences = read_sequences(args.dataset)
    if reference_hash in {sequence['wav_sha256'] for sequence in sequences}:
        raise ValueError('Reference leaked into dataset')
    for sequence in sequences:
        sequence['groups'] = groups_from_events(sequence['metadata']['events'])
    validation = [sequence for sequence in sequences if sequence['split'] == 'validation']
    detector_metrics = []
    for threshold in (3., 5., 8., 12.):
        matched = missed = extra = 0
        for sequence in validation:
            expected = [(time, 0) for time, _ in sequence['groups']]
            predicted = [(time, 0) for time, _ in detect_onsets(sequence['audio'], threshold)]
            metric = match_events(expected, predicted, .05)
            matched += metric['matched']; missed += metric['missed']; extra += metric['extra']
        detector_metrics.append((2 * matched / max(2 * matched + missed + extra, 1), threshold))
    detector_f1, detector_threshold = max(detector_metrics)
    print('Validation-selected detector:', detector_threshold, 'F1:', detector_f1, flush=True)
    for index, sequence in enumerate(sequences):
        sequence['candidates'] = detect_onsets(sequence['audio'], detector_threshold)
        sequence['examples'] = make_examples(sequence, args.seed + index, detector_threshold)
    reference_audio, reference_rate = sf.read(reference, always_2d=True)
    reference_audio = resample_poly(reference_audio.mean(1), 1, reference_rate // RATE)
    expected_groups = reference_groups(annotation)
    reference_candidates = detect_onsets(reference_audio, detector_threshold)
    reports = []

    for post_ms in args.windows:
        if post_ms not in WINDOWS:
            raise ValueError('Use a predefined causal comparison window')
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        directory = args.out / f'post_{post_ms}ms'
        directory.mkdir()

        def arrays(split):
            inputs, labels = [], []
            for sequence in sequences:
                if sequence['split'] != split:
                    continue
                for time, pitches in sequence['examples']:
                    label = np.zeros(NOTES, np.float32)
                    for pitch in pitches:
                        label[pitch - MIN_NOTE] = 1
                    inputs.append(event_features(sequence['audio'], time, post_ms))
                    labels.append(label)
            return np.stack(inputs), np.stack(labels)

        train_x, train_y = arrays('train')
        val_x, val_y = arrays('validation')
        inputs = tf.keras.Input(train_x.shape[1:])
        hidden = inputs
        for filters in (8, 16, 24):
            hidden = tf.keras.layers.Conv2D(filters, (3, 5), padding='same', activation='relu')(hidden)
            hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
        hidden = tf.keras.layers.AveragePooling2D((hidden.shape[1], 1))(hidden)
        hidden = tf.keras.layers.Flatten()(hidden)
        logits = tf.keras.layers.Dense(NOTES, name='attacked_midi_notes')(hidden)
        model = tf.keras.Model(inputs, logits)

        def loss(truth, predicted):
            return tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(truth, predicted, 8.), axis=-1)

        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
        print('WINDOW', post_ms, 'train/validation', len(train_x), len(val_x), flush=True)
        history = model.fit(train_x, train_y, validation_data=(val_x, val_y), batch_size=128,
                            epochs=args.epochs, verbose=2, callbacks=[
                                tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)])
        model.save(directory / 'float.keras')
        (directory / 'history.json').write_text(json.dumps(history.history, indent=2))
        converter = trainer.converter_for_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        representative = train_x[np.random.default_rng(args.seed).choice(len(train_x), min(500, len(train_x)), replace=False)]
        converter.representative_dataset = lambda: ([sample[None]] for sample in representative)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        path = directory / 'int8.tflite'
        path.write_bytes(converter.convert())
        validation_logits, _, _ = trainer.tflite_logits(path, val_x)
        probability = trainer.sigmoid(validation_logits)
        candidates = []
        for threshold in np.arange(.2, .91, .1):
            prediction = probability >= threshold
            matched = np.sum(prediction & (val_y > 0))
            extra = np.sum(prediction & (val_y == 0)); missed = np.sum(~prediction & (val_y > 0))
            candidates.append((float(2 * matched / max(2 * matched + extra + missed, 1)), float(threshold)))
        validation_f1, threshold = max(candidates)
        report = {'post_ms': post_ms, 'pre_ms': PRE * 1000, 'threshold': threshold,
                  'validation_example_f1': validation_f1, 'detector_threshold': detector_threshold,
                  'group_ms': GROUP * 1000, 'note_range': [MIN_NOTE, MAX_NOTE],
                  'reference_sha256': reference_hash, 'annotation_sha256': hashlib.sha256(annotation.read_bytes()).hexdigest(),
                  'cpu_inference_and_transport_ms': 'not measured on target; reported latency is audio availability only'}

        def evaluate(audio, true_groups, candidates, name):
            usable = [(time, ready) for time, ready in candidates if time + post_ms / 1000 <= len(audio) / RATE]
            if usable:
                tensors = np.stack([event_features(audio, time, post_ms) for time, _ in usable])
                probabilities = trainer.sigmoid(trainer.tflite_logits(path, tensors)[0])
            else:
                probabilities = np.empty((0, NOTES))
            events, latency = evaluate_groups([(time, set()) for time, _ in usable], probabilities,
                                              threshold, [ready for _, ready in usable], post_ms)
            decisions = [(time + wait / 1000, pitch) for (time, pitch), wait in zip(events, latency)]
            expected = flatten_groups(true_groups)
            metrics = {str(tolerance): match_events(expected, events, tolerance) for tolerance in (.05, .1)}
            return events, {'events': metrics, 'candidate_count': len(usable), 'emitted_notes': len(events),
                            'median_audio_wait_ms': float(np.median(latency)) if latency else None,
                            'predicted_events': events, 'audio_ready_events': decisions,
                            'audio_ready_scores': {str(tolerance): match_events(expected, decisions, tolerance)
                                                  for tolerance in (.05, .1)}}

        oracle_candidates = [(time, time) for time, _ in expected_groups]
        _, report['reference_oracle'] = evaluate(reference_audio, expected_groups, oracle_candidates, 'oracle')
        midi_events, report['reference_pipeline'] = evaluate(reference_audio, expected_groups, reference_candidates, 'pipeline')
        report['reference_onset_detector'] = match_events([(time, 0) for time, _ in expected_groups],
            [(time, 0) for time, _ in reference_candidates], .05)
        validation_end_to_end = []
        for sequence in validation:
            _, result = evaluate(sequence['audio'], sequence['groups'],
                                 sequence['candidates'], 'validation')
            validation_end_to_end.append(result['events']['0.05'])
        matched = sum(metric['matched'] for metric in validation_end_to_end)
        extra = sum(metric['extra'] for metric in validation_end_to_end)
        missed = sum(metric['missed'] for metric in validation_end_to_end)
        report['validation_pipeline_f1'] = 2 * matched / max(2 * matched + extra + missed, 1)
        import pretty_midi
        from gen_chords import find_soundfont, render_midi
        import tempfile
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(27)
        for start, end, pitch in fixed_notes(report['reference_pipeline']['audio_ready_events']):
            if end > start:
                instrument.notes.append(pretty_midi.Note(90, pitch, start, end))
        midi.instruments.append(instrument)
        midi.write(str(directory / 'reference.mid'))
        with tempfile.TemporaryDirectory() as temporary:
            rendered, rate = render_midi(midi, find_soundfont(None), 44100, .35, temporary)
        sf.write(directory / 'reference.wav', rendered, rate)
        (directory / 'scores.json').write_text(json.dumps(report, indent=2))
        reports.append(report)
        print(json.dumps(report, indent=2), flush=True)
        del train_x, train_y, val_x, val_y
    best = max(reports, key=lambda report: (report['validation_pipeline_f1'], -report['post_ms']))
    summary = {'windows': reports, 'selected_post_ms': best['post_ms'], 'selection': 'validation pipeline F1 at 50 ms, shorter on ties',
               'dataset_manifest_sha256': hashlib.sha256((args.dataset / 'performances.csv').read_bytes()).hexdigest(),
               'seed': args.seed, 'fixed_note_duration_s': 1., 'firmware_changed': False,
               'midi_clock': 'audio-ready decision times; target inference and transport latency not yet measured'}
    (args.out / 'comparison.json').write_text(json.dumps(summary, indent=2))
    print('VALIDATION-SELECTED POST WINDOW:', best['post_ms'], flush=True)


if __name__ == '__main__':
    main()