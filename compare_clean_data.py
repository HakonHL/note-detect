#!/usr/bin/env python3
"""Matched clean-data A/B/C/D experiment for onset-gated absolute MIDI."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from event_midi_prototype import (RATE, MIN_NOTE, MAX_NOTE, NOTES, PRE, event_features, detect_onsets,
                                  reference_groups, flatten_groups, fixed_notes)
from train_event_prototype import match_events
from prepare_real_dataset import active_regions

BASE = Path('recordings/realchords')
OPEN = (40, 45, 50, 55, 59, 64)
POST_MS = 96
DETECTOR_THRESHOLD = 5.


def read_audio(path):
    audio, rate = sf.read(path, always_2d=True, dtype='float32')
    divisor = np.gcd(rate, RATE)
    audio = resample_poly(audio.mean(1), RATE // divisor, rate // divisor)
    return audio.astype(np.float32)


def level_match(audio):
    return audio * (.4 / max(float(np.max(np.abs(audio))), 1e-9))


def pitches_for(stem, time, position=0):
    shapes = {'A': [None, 0, 2, 2, 2, 0] if time < 70 else [5, 7, 7, 6, 5, 5],
              'C': [None, 3, 2, 0, 1, 0] if time < 60 else [None, 3, 5, 5, 5, 3],
              'C#aug': [None, 4, 3, 2, 2, None], 'Dm7': [None, None, 0, 5, 6, 5]}
    if stem in shapes:
        frets = shapes[stem]
    elif stem == 'powerEascend':
        frets = [position, position + 2, position + 2, None, None, None]
    elif stem == 'powerAascend':
        frets = [None, position, position + 2, position + 2, None, None]
    elif stem == 'shapeEascend':
        frets = [position, position + 2, position + 2, position + 1, position, position]
    elif stem == 'shapeAascend':
        frets = [None, position, position + 2, position + 2, position + 2, position]
    else:
        raise ValueError(stem)
    return sorted({note + fret for note, fret in zip(OPEN, frets) if fret is not None})


def example(audio, time, pitches, identity, source, split, **extra):
    return {'audio': audio, 'time': float(time), 'pitches': list(pitches), 'id': identity,
            'source': source, 'source_files': [source], 'split': split, **extra}


def isolated_examples():
    root = BASE / 'pickup_long_notes'
    result = []
    originals = {}
    for row in csv.DictReader((root / 'notes_full.csv').open()):
        split = {0: 'train', 1: 'validation', 2: 'test'}[int(row['pick_index'])]
        path = root / row['file']
        original_path = BASE / 'pickup_long' / row['source']
        if row['source'] not in originals:
            originals[row['source']] = read_audio(original_path)
        original = originals[row['source']]
        start = round(float(row['source_start_s']) * RATE)
        prefix = original[max(0, start - round(.14 * RATE)):start]
        audio = level_match(np.concatenate([prefix, read_audio(path)]))
        result.append(example(audio, .01 + len(prefix) / RATE, [int(row['midi'])], row['file'], str(path), split,
                              context_source=str(original_path),
                              string=int(row['string']), fret=int(row['fret'])))
    return result


def chord_examples():
    splits = {'A': 'train', 'C': 'train', 'shapeEascend': 'train', 'powerEascend': 'train',
              'C#aug': 'validation', 'powerAascend': 'validation', 'Dm7': 'test', 'shapeAascend': 'test'}
    result, audit = [], []
    for stem, split in splits.items():
        path = BASE / 'pickup' / f'{stem}.mp3'
        audio = read_audio(path)
        regions = active_regions(audio)
        if 'ascend' in stem and len(regions) != 12:
            raise ValueError(f'{stem}: expected 12 chord positions, found {len(regions)}')
        candidates = detect_onsets(audio, DETECTOR_THRESHOLD)
        for position, (start, end) in enumerate(regions):
            start_s, end_s = start / RATE, end / RATE
            boundary = {'A': 70., 'C': 60.}.get(stem)
            if boundary is not None and start_s < boundary + .5 and end_s > boundary - .5:
                audit.append({'source': str(path), 'position': position, 'status': 'excluded_voicing_boundary'})
                continue
            options = [time for time, _ in candidates if start_s - .08 <= time <= start_s + .12]
            onset = min(options) if options else start_s
            left = max(0, round((onset - .15) * RATE))
            right = min(len(audio), max(end, round((onset + .3) * RATE)))
            clip = level_match(audio[left:right].copy())
            pitches = pitches_for(stem, onset, position)
            result.append(example(clip, onset - left / RATE, pitches, f'{stem}:{position}', str(path), split))
            audit.append({'source': str(path), 'position': position, 'start_s': start_s, 'end_s': end_s,
                          'onset_s': onset, 'midi': pitches, 'split': split,
                          'status': 'whole_chord_user_voicing_automatic_attack'})
    return result, audit


def repick_examples():
    root = BASE / 'pickup_long_notes'
    originals = {}
    picks = {}
    for row in csv.DictReader((root / 'repick_picks.csv').open()):
        picks.setdefault(row['file'], []).append(float(row['time_in_clip_s']))
    result = []
    for row in csv.DictReader((root / 'repick_clips.csv').open()):
        fret = int(row['fret'])
        split = 'validation' if fret % 6 == 4 else 'test' if fret % 6 == 5 else 'train'
        path = root / row['file']
        original_path = BASE / 'pickup_long' / row['source']
        if row['source'] not in originals:
            originals[row['source']] = read_audio(original_path)
        original = originals[row['source']]
        start = round(float(row['source_start_s']) * RATE)
        prefix = original[max(0, start - round(.14 * RATE)):start]
        audio = level_match(np.concatenate([prefix, read_audio(path)]))
        for number, time in enumerate(picks[row['file']]):
            time += len(prefix) / RATE
            if time + .096 <= len(audio) / RATE:
                result.append(example(audio, time, [int(row['midi'])], f'{row["file"]}:{number}', str(path), split,
                                      context_source=str(original_path)))
    return result


def mixture_examples(isolated, count, rng):
    result = []
    for split in ('train', 'validation', 'test'):
        pool = [item for item in isolated if item['split'] == split]
        for number in range(count):
            anchor = pool[number % len(pool)]
            strings = rng.choice([1, 2, 3, 4, 5, 6], p=[.15, .3, .3, .15, .05, .05])
            choices = [anchor]
            for string in rng.choice([value for value in range(1, 7) if value != anchor['string']],
                                     size=int(strings) - 1, replace=False):
                candidates = [item for item in pool if item['string'] == string]
                choices.append(candidates[int(rng.integers(len(candidates)))])
            audio = np.zeros(RATE, np.float32)
            onset = .3
            pitches = []
            for index, item in enumerate(choices):
                background = index > 0 and rng.random() < .35
                time = .02 if background else onset + rng.uniform(0, .004)
                place = round((time - item['time']) * RATE)
                start = max(0, place)
                source_start = max(0, -place)
                length = min(len(item['audio']) - source_start, len(audio) - start)
                audio[start:start + length] += item['audio'][source_start:source_start + length] * 10 ** (rng.uniform(-6, 0) / 20)
                if not background:
                    pitches.extend(item['pitches'])
            result.append(example(level_match(audio), onset, sorted(set(pitches)), f'mixture:{split}:{number}',
                                  ' + '.join(item['source'] for item in choices), split,
                                  source_files=[item['source'] for item in choices]))
    return result


def shared_negatives(isolated, count, rng):
    result = []
    noise_path = BASE / 'pickup/noise.mp3'
    noise = read_audio(noise_path)
    block = RATE // 2
    noise_blocks = noise[:len(noise) // block * block].reshape(-1, block)
    quiet = np.flatnonzero(np.sqrt(np.mean(noise_blocks**2, axis=1)) < 10 ** (-70 / 20))
    for split_number, split in enumerate(('train', 'validation', 'test')):
        pool = [item for item in isolated if item['split'] == split]
        quiet_indices = quiet[split_number::3]
        for number in range(count):
            item = pool[number % len(pool)]
            kind = ('silence', 'sustain', 'release')[number % 3]
            if kind == 'silence':
                index = int(quiet_indices[(number // 3) % len(quiet_indices)])
                result.append(example(noise_blocks[index].copy(), .25, [], f'negative:{split}:{number}',
                                      str(noise_path), split, kind=kind, noise_block=index))
                continue
            maximum = len(item['audio']) / RATE - .11
            time = float(rng.uniform(max(.3, item['time'] + .2), max(item['time'] + .201, maximum)))
            audio = item['audio']
            if kind == 'release':
                audio = audio.copy()
                end = round(time * RATE)
                fade = min(round(.05 * RATE), end)
                audio[end - fade:end] *= np.linspace(1, 0, fade)
                audio[end:] = 0
            result.append(example(audio, time, [], f'negative:{split}:{number}', item['source'], split, kind=kind))
    return result


def tensor_examples(items):
    inputs = np.stack([event_features(item['audio'], item['time'], POST_MS) for item in items])
    labels = np.zeros((len(items), NOTES), np.float32)
    for index, item in enumerate(items):
        for pitch in item['pitches']:
            labels[index, pitch - MIN_NOTE] = 1
    return inputs, labels


def label_metrics(truth, prediction):
    truth = truth > .5
    matched = int(np.sum(truth & prediction)); extra = int(np.sum(~truth & prediction))
    missed = int(np.sum(truth & ~prediction))
    return {'matched_note_labels': matched, 'extra_note_labels': extra, 'missed_note_labels': missed,
            'f1': 2 * matched / max(2 * matched + extra + missed, 1),
            'exact_group_accuracy': float(np.mean(np.all(truth == prediction, axis=1)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/clean_abcd_20261026'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--steps-per-epoch', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--paired-repicks', action='store_true', help='compare matched natural re-pick mixtures and sustain reconstructions')
    parser.add_argument('--source-attack-times', type=Path, help='verified source timings required for new paired training')
    args = parser.parse_args()
    if args.paired_repicks and args.source_attack_times is None:
        parser.error('Paired training requires --source-attack-times; source cut boundaries are not verified attacks')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose a new experiment directory')
    import tensorflow as tf
    import train_notes_cnn as trainer
    trainer.tf = tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    rng = np.random.default_rng(args.seed)
    if args.paired_repicks:
        from paired_repick_data import paired_examples
        conditions, isolated, chord_audit = paired_examples(rng, attack_times=args.source_attack_times)
    else:
        isolated = isolated_examples()
        chords, chord_audit = chord_examples()
        repicks = repick_examples()
        mixtures = mixture_examples(isolated, 100, rng)
        conditions = {'A_isolated': isolated, 'B_real_chords': chords, 'C_mixtures': mixtures, 'D_real_repicks': repicks}
    count = min(sum(item['split'] == 'train' for item in items) for items in conditions.values())
    negatives = shared_negatives(isolated, count, rng)
    validation, testing = [], []
    paired_selection = {}
    for items in conditions.values():
        for split, target in [('validation', validation), ('test', testing)]:
            pool = [item for item in items if item['split'] == split]
            if args.paired_repicks:
                if split not in paired_selection:
                    paired_selection[split] = rng.permutation(len(pool))[:min(100, len(pool))]
                indices = paired_selection[split]
            else:
                indices = rng.permutation(len(pool))[:min(12, len(pool))]
            target.extend(pool[index] for index in indices)
    validation.extend(item for item in negatives if item['split'] == 'validation')
    testing.extend(item for item in negatives if item['split'] == 'test')
    val_x, val_y = tensor_examples(validation)
    test_x, test_y = tensor_examples(testing)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'source_audit.json').write_text(json.dumps(chord_audit, indent=2))
    reference_path = BASE / 'pickup_long/referenceTrack.wav'
    reference = read_audio(reference_path)
    expected_groups = reference_groups(reference_path.with_suffix('.absolute.events.csv'))
    expected = flatten_groups(expected_groups)
    detected = detect_onsets(reference, DETECTOR_THRESHOLD)
    reference_inputs = {}
    for mode, candidates in [('oracle', [(time, time) for time, _ in expected_groups]), ('pipeline', detected)]:
        reference_inputs[mode] = (candidates, np.stack([event_features(reference, time, POST_MS) for time, _ in candidates]))
    comparison = []
    for name, items in conditions.items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        pool = [item for item in items if item['split'] == 'train']
        chosen = pool if len(pool) == count else [pool[index] for index in rng.permutation(len(pool))[:count]]
        train_items = chosen + [item for item in negatives if item['split'] == 'train']
        train_x, train_y = tensor_examples(train_items)
        inputs = tf.keras.Input(train_x.shape[1:])
        hidden = inputs
        for filters in (8, 16, 24):
            hidden = tf.keras.layers.Conv2D(filters, (3, 5), padding='same', activation='relu')(hidden)
            hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
        hidden = tf.keras.layers.AveragePooling2D((hidden.shape[1], 1))(hidden)
        hidden = tf.keras.layers.Flatten()(hidden)
        model = tf.keras.Model(inputs, tf.keras.layers.Dense(NOTES, name='attacked_midi_notes')(hidden))

        def loss(truth, prediction):
            return tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(truth, prediction, 8.), axis=-1)

        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
        dataset = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(len(train_x), seed=args.seed).repeat().batch(32)
        print('CONDITION', name, 'unique positive groups', count, 'training examples', len(train_x), flush=True)
        history = model.fit(dataset, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                            validation_data=(val_x, val_y), verbose=2)
        directory = args.out / name
        directory.mkdir()
        model.save(directory / 'float.keras')
        converter = trainer.converter_for_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([sample[None]] for sample in train_x)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        model_path = directory / 'int8.tflite'
        model_path.write_bytes(converter.convert())
        val_probability = trainer.sigmoid(trainer.tflite_logits(model_path, val_x)[0])
        choices = [(label_metrics(val_y, val_probability >= threshold)['f1'], float(threshold))
                   for threshold in np.arange(.2, .91, .1)]
        _, threshold = max(choices)
        report = {'condition': name, 'seed': args.seed, 'clean_only': True, 'post_ms': POST_MS,
                  'positive_groups': count, 'negative_groups': count, 'threshold': threshold,
                  'epochs': args.epochs, 'steps_per_epoch': args.steps_per_epoch, 'batch_size': 32,
                  'observed_training_crop_seconds_per_pass': len(train_x) * (PRE + POST_MS / 1000),
                  'source_count': len({source for item in chosen for source in item['source_files']}),
                  'source_available_duration_s': sum(sf.info(source).duration for source in sorted({
                      source for item in chosen for source in item['source_files']})),
                  'positive_note_labels': int(train_y.sum()),
                  'paired_repicks': args.paired_repicks,
                  'shared_training_negative_sha256': hashlib.sha256(train_x[-count:].tobytes()).hexdigest(),
                  'shared_validation_sha256': hashlib.sha256(val_x.tobytes() + val_y.tobytes()).hexdigest(),
                  'shared_test_sha256': hashlib.sha256(test_x.tobytes() + test_y.tobytes()).hexdigest(),
                  'positive_label_sha256': hashlib.sha256(train_y[:count].tobytes()).hexdigest(),
                  'pitch_counts': dict(Counter(str(pitch) for item in chosen for pitch in item['pitches'])),
                  'shared_validation': label_metrics(val_y, val_probability >= threshold),
                  'shared_test': label_metrics(test_y, trainer.sigmoid(trainer.tflite_logits(model_path, test_x)[0]) >= threshold),
                  'reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  'onset_detector': {'threshold': DETECTOR_THRESHOLD, 'source': 'fixed previous validation selection'},
                  'reference': {}}
        for mode, (candidates, tensors) in reference_inputs.items():
            probability = trainer.sigmoid(trainer.tflite_logits(model_path, tensors)[0])
            events, decisions = [], []
            for (time, available), values in zip(candidates, probability):
                for index in np.flatnonzero(values >= threshold):
                    events.append((time, int(index + MIN_NOTE)))
                    decisions.append((max(available, time + POST_MS / 1000), int(index + MIN_NOTE)))
            report['reference'][mode] = {str(tolerance): match_events(expected, events, tolerance) for tolerance in (.05, .1)}
            report['reference'][mode]['predicted_events'] = events
            if mode == 'pipeline':
                import pretty_midi
                from gen_chords import find_soundfont, render_midi
                import tempfile
                midi = pretty_midi.PrettyMIDI()
                instrument = pretty_midi.Instrument(27)
                for start, end, pitch in fixed_notes(decisions):
                    if end > start:
                        instrument.notes.append(pretty_midi.Note(90, pitch, start, end))
                midi.instruments.append(instrument)
                midi.write(str(directory / 'reference.mid'))
                if instrument.notes:
                    with tempfile.TemporaryDirectory() as temporary:
                        audio, rate = render_midi(midi, find_soundfont(None), 44100, .35, temporary)
                    sf.write(directory / 'reference.wav', audio, rate)
                else:
                    sf.write(directory / 'reference.wav', np.zeros(round(6.4 * 44100)), 44100)
        provenance = [{key: value for key, value in item.items() if key != 'audio'} for item in train_items]
        (directory / 'training_examples.json').write_text(json.dumps(provenance, indent=2))
        (directory / 'history.json').write_text(json.dumps(history.history, indent=2))
        (directory / 'scores.json').write_text(json.dumps(report, indent=2))
        comparison.append(report)
        print(json.dumps(report, indent=2), flush=True)
    common = {'matched_positive_groups': count, 'shared_negative_groups': count,
              'shared_validation_examples': [{key: value for key, value in item.items() if key != 'audio'} for item in validation],
              'shared_test_examples': [{key: value for key, value in item.items() if key != 'audio'} for item in testing],
              'results': comparison, 'limitations': ['One seed; few unique real chord strikes.',
              'Chord strikes are whole-chord groups, not individually timed strings.',
              'A/C source splits are by recorded pick; D is by whole fret clip; B is by source file.',
              'Pitch and label-cardinality distributions differ and are reported, not perfectly matched.',
                  'Host int8 inference only; no firmware or Axon hardware timing changes.']}
    if args.paired_repicks:
        common['limitations'] = ['Matched note/pick schedules and shared gains; source timbre and natural attack dynamics differ.',
            'One seed and a limited library of recorded re-picks; mixtures are derived examples, not independent takes.',
            'Some source schedules excluded because sustained samples were too short; exclusions saved in source_audit.json.',
            'Source clips split before mixing, but recordings share the same guitar/session.',
            'Host int8 inference only; no firmware changes.']
    (args.out / 'comparison.json').write_text(json.dumps(common, indent=2))


if __name__ == '__main__':
    main()