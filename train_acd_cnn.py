#!/usr/bin/env python3
"""Position-grouped CV on A/C/D settled windows: train on old recordings only vs old plus the varied A/C/D notes."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
from scipy.signal import resample_poly

from compare_clean_data import read_audio
from event_midi_prototype import RATE, HOP
from train_three_notes import (CAP_S, CLASS_NAMES, CLASS_OF, FOLDS, FRAMES, SETTLE_S, SHIFTS, STRIDE, band_db,
                               build_windows, cluster_interval, fold_layout, normalize, train_fold, unit_votes)

ACD = Path('recordings/acd_notes_v2_20261029')
POSITIONS = {'A string open': (2, 0), 'A string fret 12': (2, 12), 'A string fret 3': (2, 3),
             'A string fret 15': (2, 15), 'G string fret 5': (4, 5), 'D string open': (3, 0),
             'D string fret 12': (3, 12)}
CONDITIONS = ('old_only', 'old_plus_acd')


def acd_windows():
    levels, labels, shifts, meta = [], [], [], []
    for row in csv.DictReader((ACD / 'notes.csv').open()):
        if row['status'] != 'accepted':
            raise ValueError(f'Unreviewed note {row["note_id"]}')
        audio = read_audio(ACD / row['file'])
        onset = float(row['onset_in_clip_s'])
        start, stop = onset + SETTLE_S, min(len(audio) / RATE - .05, onset + SETTLE_S + CAP_S)
        string, fret = POSITIONS[row['position']]
        peak = 20 * np.log10(float(np.max(np.abs(audio))) + 1e-12)
        for cents, up, down in SHIFTS:
            shifted = audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32)
            scale = up / down
            bands = band_db(shifted)
            first = max(7, int(np.ceil(start * scale * RATE / HOP)))
            last = int(np.floor(stop * scale * RATE / HOP)) - FRAMES
            for frame in range(first, last + 1, STRIDE):
                levels.append(bands[frame:frame + FRAMES].reshape(FRAMES // 2, 2, 96).mean(1))
                labels.append(CLASS_OF[int(row['midi']) % 12])
                shifts.append(cents)
                meta.append({'file': str(ACD / row['file']), 'source': 'acd_note', 'take': 'acd',
                             'string': string, 'fret': fret, 'octave': int(row['midi']) // 12 - 1, 'pick': 0,
                             'start_s': frame * HOP / RATE / scale, 'note_id': row['note_id'], 'peak_dbfs': peak})
    return np.stack(levels), np.asarray(labels), np.asarray(shifts), meta


def paired_interval(first, second, groups, seed=0, draws=2000):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    totals = np.array([[(first[groups == g] - second[groups == g]).sum(), (groups == g).sum()] for g in ids])
    samples = rng.integers(0, len(ids), (draws, len(ids)))
    difference = totals[samples, 0].sum(1) / totals[samples, 1].sum(1)
    return [float(np.percentile(difference, 2.5)), float(np.percentile(difference, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/acd_cnn_cv_20261029'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose a new output directory')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    old_levels, old_labels, old_shifts, _, old_meta, excluded = build_windows()
    new_levels, new_labels, new_shifts, new_meta = acd_windows()
    old_positions = {(m['string'], m['fret']) for m in old_meta}
    missing = {(m['string'], m['fret']) for m in new_meta} - old_positions
    if missing:
        raise ValueError(f'A/C/D note positions missing from the old data: {missing}')
    levels = np.concatenate([old_levels, new_levels])
    labels = np.concatenate([old_labels, new_labels])
    shifts = np.concatenate([old_shifts, new_shifts])
    meta = old_meta + new_meta
    is_acd = np.array([m['source'] == 'acd_note' for m in meta])
    position, infos, groups, group = fold_layout(meta, labels)
    plain = shifts == 0
    args.out.mkdir(parents=True)
    predictions = {(seed, condition): np.full(len(meta), -1) for seed in args.seeds for condition in CONDITIONS}
    runs = []
    for seed in args.seeds:
        for fold in range(FOLDS):
            test = plain & (group == fold)
            # Same old-only validation set for both conditions, so checkpoint selection never sees new notes.
            validation = plain & (group == (fold + 1) % FOLDS) & ~is_acd
            held = (group == fold) | (group == (fold + 1) % FOLDS)
            for condition in CONDITIONS:
                train = ~held & (~is_acd | (condition == 'old_plus_acd'))
                model, history, best = train_fold(tf, levels[train], labels[train], levels[validation],
                                                  labels[validation], seed + fold, args.epochs)
                predictions[seed, condition][test] = model(normalize(levels[test]), training=False).numpy().argmax(1)
                record = {'seed': seed, 'fold': fold, 'condition': condition, 'epochs': len(history),
                          'best_epoch': best, 'train_windows': int(train.sum()),
                          'test_old_accuracy': float(np.mean(predictions[seed, condition][test & ~is_acd] == labels[test & ~is_acd])),
                          'test_acd_windows': int((test & is_acd).sum())}
                if (test & is_acd).any():
                    record['test_acd_accuracy'] = float(np.mean(predictions[seed, condition][test & is_acd]
                                                                == labels[test & is_acd]))
                runs.append(record)
                print('RUN', json.dumps(record), flush=True)
    assert all((value[plain] >= 0).all() for value in predictions.values())
    acd_plain = plain & is_acd
    note_peaks = {m['note_id']: m['peak_dbfs'] for m in new_meta}
    edges = np.percentile(list(note_peaks.values()), [100 / 3, 200 / 3])
    level_band = np.array(['' if m['source'] != 'acd_note' else
                           'quiet' if m['peak_dbfs'] < edges[0] else 'medium' if m['peak_dbfs'] < edges[1] else 'loud'
                           for m in meta])
    report = {'seeds': args.seeds, 'folds': FOLDS, 'excluded_uncertain_clips': excluded,
              'windows_unaugmented': {'old': int((plain & ~is_acd).sum()), 'acd': int(acd_plain.sum())},
              'acd_notes': len(note_peaks), 'acd_level_band_edges_dbfs': edges.tolist(), 'runs': runs,
              'conditions': {}, 'limitations': [
                  'Settled windows only (from 0.3 s after the onset); says nothing yet about the first 100 ms.',
                  'The 133 new notes come from 7 string/fret positions; held-out positions are the unit of generalisation.',
                  'Peak level is a proxy for picking strength; pickup setting and thumb picks are not labelled.',
                  'One guitar; three classes.']}
    correct = {}
    for condition in CONDITIONS:
        per_seed = [predictions[seed, condition] == labels for seed in args.seeds]
        mean = np.mean(per_seed, axis=0)
        correct[condition] = mean
        units = np.array([m.get('note_id', '') for m in meta])
        notes, hits = unit_votes(predictions[args.seeds[0], condition][acd_plain], units[acd_plain], labels[acd_plain])
        confusion = np.zeros((3, 3), int)
        np.add.at(confusion, (labels[acd_plain], predictions[args.seeds[0], condition][acd_plain]), 1)
        report['conditions'][condition] = {
            'old_window_accuracy': float(mean[plain & ~is_acd].mean()),
            'old_interval_95_by_position': cluster_interval(mean[plain & ~is_acd], position[plain & ~is_acd]),
            'acd_window_accuracy': float(mean[acd_plain].mean()),
            'acd_interval_95_by_position': cluster_interval(mean[acd_plain], position[acd_plain]),
            'acd_note_majority_accuracy_first_seed': hits / notes,
            'acd_per_seed': [float(item[acd_plain].mean()) for item in per_seed],
            'acd_by_position': {f's{s}f{f}': float(mean[acd_plain & (position == s * 100 + f)].mean())
                                for s, f in sorted({(m['string'], m['fret']) for m in new_meta})},
            'acd_by_level': {band: float(mean[acd_plain & (level_band == band)].mean()) for band in ('quiet', 'medium', 'loud')},
            'acd_per_class': {CLASS_NAMES[i]: float(mean[acd_plain & (labels == i)].mean()) for i in range(3)},
            'acd_confusion_first_seed': confusion.tolist()}
    report['acd_difference_plus_minus_old'] = {
        'mean': float((correct['old_plus_acd'] - correct['old_only'])[acd_plain].mean()),
        'interval_95_by_position': paired_interval(correct['old_plus_acd'][acd_plain], correct['old_only'][acd_plain],
                                                   position[acd_plain])}
    (args.out / 'scores.json').write_text(json.dumps(report, indent=2))
    with (args.out / 'acd_predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['note_id', 'start_s', 'true', 'fold', *[f'{c}_seed{s}' for c in CONDITIONS for s in args.seeds]])
        for index in np.flatnonzero(acd_plain):
            writer.writerow([meta[index]['note_id'], round(meta[index]['start_s'], 3), CLASS_NAMES[labels[index]], group[index],
                             *[CLASS_NAMES[predictions[s, c][index]] for c in CONDITIONS for s in args.seeds]])
    for condition, values in report['conditions'].items():
        print('CONDITION', condition, json.dumps(values), flush=True)
    print('DIFFERENCE', json.dumps(report['acd_difference_plus_minus_old']), flush=True)
    print('Saved', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
