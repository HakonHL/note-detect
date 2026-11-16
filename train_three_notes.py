#!/usr/bin/env python3
"""Position-grouped cross-validation of A/C/D pitch-class recognition on settled sustained windows."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
from scipy.signal import resample_poly

from compare_clean_data import read_audio
from event_midi_prototype import RATE, HOP
from inventory_notes import load, BASE
from source_attack_timing import load_attack_times, resolve_attack_times

CLASS_NAMES = ('A', 'C', 'D')
CLASS_OF = {9: 0, 0: 1, 2: 2}
FRAMES = 24
STRIDE = 16
SETTLE_S = .3
CAP_S = 3.
SHIFTS = ((0, 1, 1), (30, 800, 814), (-30, 814, 800))
FOLDS = 5
MAX_PITCH_ERROR_CENTS = 35
ROOT = BASE / 'pickup_long_notes'
TIMINGS = Path('artifacts/verified_all_reviewed_timings_20261027/source_attack_times.csv')


def band_db(audio):
    count = len(audio) // HOP
    padded = np.pad(audio, (512 - HOP, 0))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 512)[::HOP][:count]
    power = np.abs(np.fft.rfft(frames * np.hanning(512), n=2048, axis=1)) ** 2 / 512**2
    positions = np.geomspace(55, 7000, 96) / (RATE / 2048)
    lower = positions.astype(int)
    fraction = positions - lower
    bands = power[:, lower] * (1 - fraction) + power[:, lower + 1] * fraction
    # The floor is far below any signal, and normalize() clips relative to each window's peak.
    return (10 * np.log10(bands + 1e-20)).astype(np.float32)


def normalize(levels):
    levels = np.maximum(levels, levels.max((1, 2), keepdims=True) - 80)
    levels = levels - levels.mean((1, 2), keepdims=True)
    return (levels / 20.)[..., None].astype(np.float32)


def augment(levels, rng):
    tilt = rng.uniform(-9, 9, (len(levels), 1, 1)) * np.linspace(-.5, .5, 96)[None, None]
    return (levels + tilt + rng.normal(0, .7, levels.shape)).astype(np.float32)


def template_vectors(levels):
    values = normalize(levels)[..., 0].mean(1)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def harmonic_plan():
    frequencies = np.fft.rfftfreq(32768, 1 / RATE)
    plan = []
    for midi in range(45, 89):
        if midi % 12 not in CLASS_OF:
            continue
        f0 = 440 * 2 ** ((midi - 69) / 12)
        ranges = [(*np.searchsorted(frequencies, [f0 * h * .985, f0 * h * 1.015]), h) for h in range(1, 7)]
        plan.append((CLASS_OF[midi % 12], ranges))
    return plan


def harmonic_scores(audio, plan):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=32768))
    scores = np.zeros(3)
    for pitch_class, ranges in plan:
        scores[pitch_class] = max(scores[pitch_class],
                                  sum(spectrum[low:high + 1].max() / harmonic for low, high, harmonic in ranges))
    return scores


def salience_plan(tolerance):
    frequencies = np.fft.rfftfreq(32768, 1 / RATE)
    plan = []
    for midi in range(45, 89):
        f0 = 440 * 2 ** ((midi - 69) / 12)
        ranges = [(*np.searchsorted(frequencies, [f0 * h * (1 - tolerance), f0 * h * (1 + tolerance)]), h)
                  for h in range(1, 7)]
        plan.append((midi % 12, ranges))
    return plan


def salience(audio, plan):
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=32768))
    scores = np.zeros(12)
    for pitch_class, ranges in plan:
        scores[pitch_class] = max(scores[pitch_class],
                                  sum(spectrum[low:high + 1].max() / harmonic for low, high, harmonic in ranges))
    return scores


def assign_groups(positions, seed=42, folds=FOLDS):
    rng = np.random.default_rng(seed)
    groups = {}
    for pitch_class in range(len(CLASS_NAMES)):
        ordered = sorted((p for p, info in positions.items() if info['pc'] == pitch_class),
                         key=lambda p: (positions[p]['short_only'], positions[p]['octave'], p))
        offset = int(rng.integers(folds))
        for index, position in enumerate(ordered):
            groups[position] = (index + offset) % folds
    return groups


def fold_layout(meta, labels, seed=42):
    position = np.array([m['string'] * 100 + m['fret'] for m in meta])
    infos = {}
    for index, item in enumerate(meta):
        key = (item['string'], item['fret'])
        info = infos.setdefault(key, {'pc': int(labels[index]), 'octave': item['octave'], 'short_only': True})
        info['short_only'] &= item['source'] == 'short_single'
    groups = assign_groups(infos, seed)
    return position, infos, groups, np.array([groups[(m['string'], m['fret'])] for m in meta])


def settled_segments(row, duration, annotations, picks):
    if row['source'] == 'short_single':
        return [(0, SETTLE_S, min(duration - .05, SETTLE_S + CAP_S))]
    relative = str(Path(row['file']).relative_to(ROOT))
    original = picks[relative] if row['source'] == 'repick_clip' else [.01]
    onsets = resolve_attack_times(ROOT, relative, original, annotations)
    result = []
    for index, onset in enumerate(onsets):
        stop = onsets[index + 1] - .05 if index + 1 < len(onsets) else duration - .05
        result.append((index, onset + SETTLE_S, min(stop, onset + SETTLE_S + CAP_S)))
    return [item for item in result if item[2] - item[1] >= FRAMES * HOP / RATE + .02]


def build_windows(with_salience=False):
    annotations = load_attack_times(TIMINGS)
    picks = defaultdict(list)
    for row in csv.DictReader((ROOT / 'repick_picks.csv').open()):
        picks[row['file']].append(float(row['time_in_clip_s']))
    rows = [row for row in load() if row['midi'] % 12 in CLASS_OF]
    excluded = [row['file'] for row in rows if row['pitch_error_cents'] is not None
                and abs(row['pitch_error_cents']) > MAX_PITCH_ERROR_CENTS]
    rows = [row for row in rows if row['file'] not in excluded]
    plan = harmonic_plan()
    sal_plan = salience_plan(.03)
    levels, labels, shifts, harmonic, salient = [], [], [], [], []
    meta = []
    for row in rows:
        audio = read_audio(row['file'])
        duration = len(audio) / RATE
        segments = settled_segments(row, duration, annotations, picks)
        for cents, up, down in SHIFTS:
            shifted = audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32)
            scale = up / down
            bands = band_db(shifted)
            for pick, start, stop in segments:
                first = max(7, int(np.ceil(start * scale * RATE / HOP)))
                last = int(np.floor(stop * scale * RATE / HOP)) - FRAMES
                for frame in range(first, last + 1, STRIDE):
                    levels.append(bands[frame:frame + FRAMES].reshape(FRAMES // 2, 2, 96).mean(1))
                    labels.append(CLASS_OF[row['midi'] % 12])
                    shifts.append(cents)
                    end = (frame + FRAMES) * HOP
                    harmonic.append(harmonic_scores(shifted[end - 1536:end], plan) if cents == 0 else np.zeros(3))
                    if with_salience:
                        salient.append(salience(shifted[end - 1536:end], sal_plan))
                    meta.append({'file': row['file'], 'source': row['source'], 'take': row['take'],
                                 'string': row['string'], 'fret': row['fret'],
                                 'octave': row['midi'] // 12 - 1, 'pick': pick,
                                 'start_s': frame * HOP / RATE / scale})
    result = (np.stack(levels), np.asarray(labels), np.asarray(shifts), np.stack(harmonic), meta, excluded)
    return result + (np.stack(salient),) if with_salience else result


def build_model(tf):
    inputs = tf.keras.Input((FRAMES // 2, 96, 1))
    hidden = inputs
    for filters in (8, 16, 24):
        hidden = tf.keras.layers.Conv2D(filters, (3, 5), padding='same', activation='relu')(hidden)
        hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
    hidden = tf.keras.layers.Dropout(.3)(tf.keras.layers.Flatten()(hidden))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(len(CLASS_NAMES))(hidden))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
    return model


def train_fold(tf, train_x, train_y, val_x, val_y, seed, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model(tf)
    rng = np.random.default_rng(seed)
    validation = (normalize(val_x), val_y)
    best, weights, wait, history = np.inf, None, 0, []
    for epoch in range(epochs):
        result = model.fit(normalize(augment(train_x, rng)), train_y, batch_size=64, epochs=1, verbose=0,
                           validation_data=validation).history
        history.append({key: float(value[0]) for key, value in result.items()})
        if history[-1]['val_loss'] < best - 1e-4:
            best, weights, wait = history[-1]['val_loss'], model.get_weights(), 0
        else:
            wait += 1
            if wait >= 8:
                break
    model.set_weights(weights)
    return model, history, int(np.argmin([row['val_loss'] for row in history])) + 1


def cluster_interval(correct, groups, seed=0, draws=2000):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    totals = np.array([[correct[groups == g].sum(), (groups == g).sum()] for g in ids])
    samples = rng.integers(0, len(ids), (draws, len(ids)))
    accuracy = totals[samples, 0].sum(1) / totals[samples, 1].sum(1)
    return [float(np.percentile(accuracy, 2.5)), float(np.percentile(accuracy, 97.5))]


def unit_votes(predictions, units, truth):
    votes = defaultdict(list)
    for prediction, unit, label in zip(predictions, units, truth):
        votes[unit].append((prediction, label))
    correct = [Counter(p for p, _ in items).most_common(1)[0][0] == items[0][1] for items in votes.values()]
    return len(correct), int(np.sum(correct))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/three_notes_cv_20261028'))
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose a new output directory')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    levels, labels, shifts, harmonic, meta, excluded = build_windows()
    position, infos, groups, group = fold_layout(meta, labels, args.seed)
    plain = shifts == 0
    args.out.mkdir(parents=True)
    plan_rows = [{'fold': f, 'class': CLASS_NAMES[infos[p]['pc']], 'string': p[0], 'fret': p[1],
                  'octave': infos[p]['octave'], 'role': 'test' if g == f else 'validation' if g == (f + 1) % FOLDS else 'train'}
                 for f in range(FOLDS) for p, g in sorted(groups.items())]
    predictions = {name: np.full(len(meta), -1) for name in ('cnn', 'template', 'harmonic')}
    folds = []
    for fold in range(FOLDS):
        test = plain & (group == fold)
        validation = plain & (group == (fold + 1) % FOLDS)
        train = (group != fold) & (group != (fold + 1) % FOLDS)
        model, history, best_epoch = train_fold(tf, levels[train], labels[train], levels[validation],
                                                labels[validation], args.seed + fold, args.epochs)
        centroids = []
        reference = train & plain
        vectors = template_vectors(levels[reference])
        for label in range(3):
            centroid = vectors[labels[reference] == label].mean(0)
            centroids.append(centroid / np.linalg.norm(centroid))
        predictions['cnn'][test] = model(normalize(levels[test]), training=False).numpy().argmax(1)
        predictions['template'][test] = (template_vectors(levels[test]) @ np.stack(centroids).T).argmax(1)
        predictions['harmonic'][test] = harmonic[test].argmax(1)
        record = {'fold': fold, 'epochs_run': len(history), 'best_epoch': best_epoch,
                  'train_windows_with_augmentation': int(train.sum()), 'validation_windows': int(validation.sum()),
                  'test_windows': int(test.sum()), 'train_accuracy_unaugmented': float(np.mean(
                      model(normalize(levels[reference]), training=False).numpy().argmax(1) == labels[reference])),
                  'validation_accuracy': history[best_epoch - 1]['val_accuracy']}
        record.update({f'test_accuracy_{name}': float(np.mean(predictions[name][test] == labels[test]))
                       for name in predictions})
        folds.append(record)
        print('FOLD', json.dumps(record), flush=True)
    assert all((value[plain] >= 0).all() for value in predictions.values())
    units = np.array([f'{m["file"]}#{m["pick"]}' for m in meta])
    report = {'classes': CLASS_NAMES, 'folds': folds, 'excluded_uncertain_clips': excluded,
              'windows_unaugmented': int(plain.sum()), 'window_class_counts': np.bincount(labels[plain]).tolist(),
              'positions': len(groups), 'segments': len(set(units[plain])),
              'clips': len({m['file'] for m in meta}),
              'timings_sha256': hashlib.sha256(TIMINGS.read_bytes()).hexdigest(),
              'settings': {'window_ms': FRAMES * 4, 'stride_ms': STRIDE * 4, 'settle_s': SETTLE_S, 'cap_s_per_segment': CAP_S,
                           'augmentation': 'training only: pitch shift +/-30 cents, random spectral tilt +/-9 dB, 0.7 dB jitter',
                           'normalization': 'subtract window mean dB (gain invariant), divide by 20 dB'},
              'methods': {}, 'limitations': [
                  'Settled windows 300 ms or more after the attack; not a statement about recognition inside 96 ms.',
                  'Folds hold out whole string/fret positions, but all recordings share one guitar, pickup, and session style.',
                  'Pick strength was not deliberately varied; take number correlates with attack level.',
                  'Octave 5/6 positions are few, so some folds test an octave not seen in training.',
                  'Windows within a clip are correlated; intervals resample positions.']}
    for name, values in predictions.items():
        correct = (values == labels)[plain]
        count, hits = unit_votes(values[plain], units[plain], labels[plain])
        confusion = np.zeros((3, 3), int)
        np.add.at(confusion, (labels[plain], values[plain]), 1)
        breakdown = {}
        for field in ('source', 'take', 'octave'):
            items = defaultdict(list)
            for index in np.flatnonzero(plain):
                key = str(meta[index][field]) if field != 'take' or meta[index]['source'] == 'sustained_full' else 'n/a'
                items[key].append(values[index] == labels[index])
            breakdown[field] = {key: {'windows': len(v), 'accuracy': float(np.mean(v))} for key, v in sorted(items.items())}
        report['methods'][name] = {
            'window_accuracy': float(correct.mean()),
            'window_accuracy_95ci_by_position': cluster_interval(correct, position[plain]),
            'segment_majority_accuracy': hits / count, 'segments': count,
            'per_class_recall': {CLASS_NAMES[i]: float(confusion[i, i] / confusion[i].sum()) for i in range(3)},
            'confusion_true_rows_pred_cols': confusion.tolist(), 'breakdown': breakdown}
    (args.out / 'scores.json').write_text(json.dumps(report, indent=2))
    with (args.out / 'split_plan.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plan_rows[0]))
        writer.writeheader(); writer.writerows(plan_rows)
    with (args.out / 'oof_predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['fold', 'file', 'source', 'take', 'string', 'fret', 'octave', 'pick', 'start_s',
                         'true', 'cnn', 'template', 'harmonic'])
        for index in np.flatnonzero(plain):
            item = meta[index]
            writer.writerow([group[index], item['file'], item['source'], item['take'], item['string'], item['fret'],
                             item['octave'], item['pick'], round(item['start_s'], 3), CLASS_NAMES[labels[index]],
                             *[CLASS_NAMES[predictions[name][index]] for name in ('cnn', 'template', 'harmonic')]])
    for name, values in report['methods'].items():
        print('METHOD', name, 'window', round(values['window_accuracy'], 3), values['window_accuracy_95ci_by_position'],
              'segment', round(values['segment_majority_accuracy'], 3), values['per_class_recall'], flush=True)
    print('Saved', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
