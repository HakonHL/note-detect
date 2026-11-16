#!/usr/bin/env python3
"""How early after the pick can the A/C/D CNN decide? Position-grouped CV on windows starting 0-200 ms after onsets."""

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
from inventory_notes import load
from source_attack_timing import load_attack_times, resolve_attack_times
from train_acd_cnn import ACD, POSITIONS, acd_windows
from train_three_notes import (CLASS_NAMES, CLASS_OF, FOLDS, FRAMES, ROOT, SHIFTS, TIMINGS, band_db, build_windows,
                               cluster_interval, fold_layout, normalize, train_fold)

WINDOW_S = FRAMES * HOP / RATE
TEST_OFFSETS_S = (0., .024, .048, .096, .2)
TRAIN_OFFSETS_S = tuple(np.round(np.arange(0., .30, .016), 3))
CONDITIONS = ('settled_only', 'settled_plus_early')


def picks_with_onsets(all_classes=False):
    """Every A/C/D pick whose onset was reviewed: sustained and repick clips, and the new A/C/D notes.
    all_classes: every pitch class, labelled 0-11 (MIDI % 12)."""
    annotations = load_attack_times(TIMINGS)
    repick = defaultdict(list)
    for row in csv.DictReader((ROOT / 'repick_picks.csv').open()):
        repick[row['file']].append(float(row['time_in_clip_s']))
    label = (lambda pitch: pitch % 12) if all_classes else (lambda pitch: CLASS_OF[pitch % 12])
    result = []
    for row in load():
        if (not all_classes and row['midi'] % 12 not in CLASS_OF) or row['source'] not in ('sustained_full', 'repick_clip'):
            continue
        relative = str(Path(row['file']).relative_to(ROOT))
        original = repick[relative] if row['source'] == 'repick_clip' else [.01]
        onsets = resolve_attack_times(ROOT, relative, original, annotations)
        result.append({'path': row['file'], 'onsets': onsets, 'label': label(row['midi']),
                       'string': row['string'], 'fret': row['fret'], 'source': row['source']})
    for row in csv.DictReader((ACD / 'notes.csv').open()):
        string, fret = POSITIONS[row['position']]
        result.append({'path': str(ACD / row['file']), 'onsets': [float(row['onset_in_clip_s'])],
                       'label': label(int(row['midi'])), 'string': string, 'fret': fret,
                       'source': 'acd_note', 'note_id': row['note_id']})
    return result


def early_windows(picks, offsets, shifts):
    levels, labels, shift_values, meta = [], [], [], []
    for item in picks:
        audio = read_audio(item['path'])
        duration = len(audio) / RATE
        for cents, up, down in shifts:
            shifted = audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32)
            scale = up / down
            bands = band_db(shifted)
            for index, onset in enumerate(item['onsets']):
                limit = item['onsets'][index + 1] - .02 if index + 1 < len(item['onsets']) else duration - .02
                for offset in offsets:
                    if onset + offset + WINDOW_S > limit:
                        continue
                    frame = round((onset + offset) * scale * RATE / HOP)
                    if frame < 0 or frame + FRAMES > len(bands):
                        continue
                    levels.append(bands[frame:frame + FRAMES].reshape(FRAMES // 2, 2, 96).mean(1))
                    labels.append(item['label'])
                    shift_values.append(cents)
                    meta.append({'string': item['string'], 'fret': item['fret'], 'source': item['source'],
                                 'offset_ms': round(offset * 1000), 'pick': f'{item["path"]}#{index}'})
    return np.stack(levels), np.asarray(labels), np.asarray(shift_values), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/acd_early_windows_20261029'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose a new output directory')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    old_levels, old_labels, old_shifts, _, old_meta, _ = build_windows()
    new_levels, new_labels, new_shifts, new_meta = acd_windows()
    settled = (np.concatenate([old_levels, new_levels]), np.concatenate([old_labels, new_labels]),
               np.concatenate([old_shifts, new_shifts]), old_meta + new_meta)
    _, _, groups, settled_group = fold_layout(settled[3], settled[1])
    picks = picks_with_onsets()
    test_early = early_windows(picks, TEST_OFFSETS_S, SHIFTS[:1])
    train_early = early_windows(picks, TRAIN_OFFSETS_S, SHIFTS)
    test_group = np.array([groups[(m['string'], m['fret'])] for m in test_early[3]])
    train_group = np.array([groups[(m['string'], m['fret'])] for m in train_early[3]])
    test_offsets = np.array([m['offset_ms'] for m in test_early[3]])
    test_acd = np.array([m['source'] == 'acd_note' for m in test_early[3]])
    test_position = np.array([m['string'] * 100 + m['fret'] for m in test_early[3]])
    settled_plain = settled[2] == 0
    args.out.mkdir(parents=True)
    predictions = {(seed, condition): np.full(len(test_early[1]), -1) for seed in args.seeds for condition in CONDITIONS}
    settled_predictions = {(seed, condition): np.full(len(settled[1]), -1) for seed in args.seeds for condition in CONDITIONS}
    runs = []
    for seed in args.seeds:
        for fold in range(FOLDS):
            validation_fold = (fold + 1) % FOLDS
            # Identical validation for both conditions: settled plus test-offset early windows of the validation fold.
            val_x = np.concatenate([settled[0][settled_plain & (settled_group == validation_fold)],
                                    test_early[0][test_group == validation_fold]])
            val_y = np.concatenate([settled[1][settled_plain & (settled_group == validation_fold)],
                                    test_early[1][test_group == validation_fold]])
            settled_train = (settled_group != fold) & (settled_group != validation_fold)
            early_train = (train_group != fold) & (train_group != validation_fold)
            for condition in CONDITIONS:
                train_x, train_y = settled[0][settled_train], settled[1][settled_train]
                if condition == 'settled_plus_early':
                    train_x = np.concatenate([train_x, train_early[0][early_train]])
                    train_y = np.concatenate([train_y, train_early[1][early_train]])
                model, history, best = train_fold(tf, train_x, train_y, val_x, val_y, seed + fold, args.epochs)
                test = test_group == fold
                predictions[seed, condition][test] = model(normalize(test_early[0][test]), training=False).numpy().argmax(1)
                settled_test = settled_plain & (settled_group == fold)
                settled_predictions[seed, condition][settled_test] = model(
                    normalize(settled[0][settled_test]), training=False).numpy().argmax(1)
                record = {'seed': seed, 'fold': fold, 'condition': condition, 'epochs': len(history),
                          'best_epoch': best, 'train_windows': len(train_y),
                          'early_accuracy_by_offset_ms': {
                              str(offset): float(np.mean(predictions[seed, condition][test & (test_offsets == offset)]
                                                         == test_early[1][test & (test_offsets == offset)]))
                              for offset in sorted(set(test_offsets[test]))}}
                runs.append(record)
                print('RUN', json.dumps(record), flush=True)
    assert all((value >= 0).all() for value in predictions.values())
    report = {'seeds': args.seeds, 'window_ms': round(WINDOW_S * 1000), 'test_offsets_ms': [round(o * 1000) for o in TEST_OFFSETS_S],
              'train_offsets_ms': [round(o * 1000) for o in TRAIN_OFFSETS_S],
              'picks': {source: sum(1 for p in picks if p['source'] == source for _ in p['onsets'])
                        for source in ('sustained_full', 'repick_clip', 'acd_note')},
              'decision_time_ms': {str(round(o * 1000)): round((o + WINDOW_S) * 1000) for o in TEST_OFFSETS_S},
              'runs': runs, 'conditions': {}, 'limitations': [
                  'Onsets are reviewed but carry roughly 10-20 ms uncertainty on the older recordings.',
                  'Decision time counts only the window; detector delay and inference time come on top.',
                  'Short single-note clips are excluded because their onsets were never reviewed.',
                  'One guitar; three classes; single notes only.']}
    for condition in CONDITIONS:
        correct = np.mean([predictions[seed, condition] == test_early[1] for seed in args.seeds], axis=0)
        settled_correct = np.mean([settled_predictions[seed, condition] == settled[1] for seed in args.seeds], axis=0)
        by_offset = {}
        for offset in report['test_offsets_ms']:
            mask = test_offsets == offset
            confusion = np.zeros((3, 3), int)
            np.add.at(confusion, (test_early[1][mask], predictions[args.seeds[0], condition][mask]), 1)
            by_offset[str(offset)] = {
                'picks': int(mask.sum()), 'accuracy': float(correct[mask].mean()),
                'interval_95_by_position': cluster_interval(correct[mask], test_position[mask]),
                'old_accuracy': float(correct[mask & ~test_acd].mean()),
                'acd_accuracy': float(correct[mask & test_acd].mean()),
                'per_class': {CLASS_NAMES[i]: float(correct[mask & (test_early[1] == i)].mean()) for i in range(3)},
                'confusion_first_seed': confusion.tolist()}
        report['conditions'][condition] = {'early': by_offset,
                                           'settled_accuracy': float(settled_correct[settled_plain].mean())}
    (args.out / 'scores.json').write_text(json.dumps(report, indent=2))
    with (args.out / 'early_predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pick', 'source', 'string', 'fret', 'offset_ms', 'true', 'fold',
                         *[f'{c}_seed{s}' for c in CONDITIONS for s in args.seeds]])
        for index, item in enumerate(test_early[3]):
            writer.writerow([item['pick'], item['source'], item['string'], item['fret'], item['offset_ms'],
                             CLASS_NAMES[test_early[1][index]], test_group[index],
                             *[CLASS_NAMES[predictions[s, c][index]] for c in CONDITIONS for s in args.seeds]])
    for condition, values in report['conditions'].items():
        print('CONDITION', condition, 'settled', round(values['settled_accuracy'], 4))
        for offset, row in values['early'].items():
            print(f'  start +{offset} ms (decide at {report["decision_time_ms"][offset]} ms): '
                  f'{row["accuracy"]:.3f} {row["interval_95_by_position"]} old {row["old_accuracy"]:.3f} '
                  f'acd {row["acd_accuracy"]:.3f} n={row["picks"]}', flush=True)
    print('Saved', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
