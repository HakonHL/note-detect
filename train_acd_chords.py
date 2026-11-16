#!/usr/bin/env python3
"""A/C/D two-note chords: synthetic reference from held-out positions, multi-label CNN trained on real-note mixtures."""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from compare_clean_data import read_audio
from eval_early_windows import picks_with_onsets
from event_midi_prototype import RATE, HOP, detect_onsets
from train_three_notes import CLASS_NAMES, FRAMES, SHIFTS, augment, band_db, normalize

# Groups 2 and 4 of the A/C/D position folds: together they allow A+C, A+D and C+D on two strings.
TEST_POSITIONS = {(2, 12), (4, 2), (4, 5), (2, 3), (6, 8), (4, 7), (2, 5), (6, 10)}
REFERENCE = Path('captures/acd_chord_reference_synth_20261029')
PRE_S = .2
SEGMENT_S = 1.
MAX_SPREAD_S = .010
MAX_FRET_SPAN = 5
TRAIN_OFFSETS_S = tuple(np.round(np.arange(0., .30, .016), 3)) + (.4, .5, .6)
TEST_OFFSETS_S = (0., .024, .048, .096)
PAIRS = ((0, 1), (0, 2), (1, 2))
DETECTOR_THRESHOLD = 8.
MATCH_S = .05
REVIEW_EXCLUSIONS = Path('recordings/realchords/pickup_long_notes/review_exclusions.csv')


def load_pool(require_s, all_classes=False):
    pool = []
    cache = {}
    excluded = {row['pick_id'] for row in csv.DictReader(REVIEW_EXCLUSIONS.open())} if REVIEW_EXCLUSIONS.exists() else set()
    for item in picks_with_onsets(all_classes):
        if item['path'] not in cache:
            audio = read_audio(item['path'])
            cache[item['path']] = [audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32)
                                   for cents, up, down in SHIFTS]
        duration = len(cache[item['path']][0]) / RATE
        for index, onset in enumerate(item['onsets']):
            pick_id = f'{item["path"]}#{index}'
            if pick_id in excluded:
                continue
            limit = item['onsets'][index + 1] - .02 if index + 1 < len(item['onsets']) else duration - .02
            if limit - onset < require_s:
                continue
            pool.append({'id': pick_id, 'audio': cache[item['path']], 'onset': onset, 'limit': limit,
                         'label': item['label'], 'string': item['string'], 'fret': item['fret'],
                         'source': item['source'], 'test': (item['string'], item['fret']) in TEST_POSITIONS})
    return pool


def note_segment(pick, length_s, shift=0):
    cents, up, down = SHIFTS[shift]
    scale = up / down
    audio = pick['audio'][shift]
    onset, limit = round(pick['onset'] * scale * RATE), round(pick['limit'] * scale * RATE)
    count = round(length_s * RATE)
    start = onset - round(PRE_S * RATE)
    segment = np.zeros(count, np.float32)
    left, right = max(start, 0), min(limit, start + count)
    segment[left - start:right - start] = audio[left:right]
    end = right - start
    fade = min(round(.02 * RATE), end)
    segment[end - fade:end] *= np.linspace(1, 0, fade, dtype=np.float32)
    return segment


def playable(first, second):
    if first['string'] == second['string'] or first['label'] == second['label']:
        return False
    fretted = [pick['fret'] for pick in (first, second) if pick['fret'] > 0]
    return len(fretted) < 2 or abs(fretted[0] - fretted[1]) <= MAX_FRET_SPAN


def chord_candidates(pool):
    return {pair: [(a, b) for a in pool if a['label'] == pair[0] for b in pool
                   if b['label'] == pair[1] and playable(a, b)] for pair in PAIRS}


def choose(rng, pool, candidates, pair, label=None):
    if pair is None:
        subset = [pick for pick in pool if pick['label'] == label]
        return [subset[int(rng.integers(len(subset)))]]
    picks = list(candidates[pair][int(rng.integers(len(candidates[pair])))])
    rng.shuffle(picks)
    return picks


def make_event(rng, picks, length_s, shift_choices):
    audio = np.zeros(round(length_s * RATE), np.float32)
    parts = []
    for index, pick in enumerate(picks):
        delay = 0. if index == 0 else float(rng.uniform(0, MAX_SPREAD_S))
        gain_db = float(rng.uniform(-6, 0))
        shift = int(rng.choice(shift_choices))
        segment = note_segment(pick, length_s, shift)
        offset = round(delay * RATE)
        audio[offset:] += segment[:len(audio) - offset] * 10 ** (gain_db / 20)
        parts.append({'pick': pick['id'], 'label': CLASS_NAMES[pick['label']], 'string': pick['string'],
                      'fret': pick['fret'], 'delay_ms': round(delay * 1000, 1), 'gain_db': round(gain_db, 1)})
    target = np.zeros(3, np.float32)
    for pick in picks:
        target[pick['label']] = 1
    return audio, target, parts


def window(bands, offset_s):
    frame = round((PRE_S + offset_s) * RATE / HOP)
    return bands[frame:frame + FRAMES].reshape(FRAMES // 2, 2, 96).mean(1)


def make_set(rng, pool, singles_per_class, chords_per_pair, offsets_per_event, shift_choices):
    x, y, kinds = [], [], []
    candidates = chord_candidates(pool)
    events = [(None, label) for label in range(3) for _ in range(singles_per_class)]
    events += [(pair, None) for pair in PAIRS for _ in range(chords_per_pair)]
    for pair, label in events:
        audio, target, _ = make_event(rng, choose(rng, pool, candidates, pair, label), SEGMENT_S, shift_choices)
        bands = band_db(audio)
        choices = [0.] + list(rng.choice(TRAIN_OFFSETS_S[1:], offsets_per_event - 1, replace=False))
        for offset in choices:
            x.append(window(bands, float(offset)))
            y.append(target)
            kinds.append('single' if pair is None else 'chord')
    return np.stack(x), np.stack(y), np.array(kinds)


def build_reference(args):
    if REFERENCE.exists() and any(REFERENCE.iterdir()):
        raise ValueError(f'Refusing to overwrite {REFERENCE}')
    rng = np.random.default_rng(args.seed)
    pool = [pick for pick in load_pool(2.05) if pick['test']]
    events = [None] * 12 + [pair for pair in PAIRS for _ in range(8)]
    rng.shuffle(events)
    ring_s, gap_s, lead_s = 2., .4, .5
    track = [np.zeros(round(lead_s * RATE), np.float32)]
    rows, cursor = [], lead_s
    singles = Counter()
    candidates = chord_candidates(pool)
    for pair in events:
        label = None
        if pair is None:
            label = min(range(3), key=lambda c: singles[c])
            singles[label] += 1
        audio, target, parts = make_event(rng, choose(rng, pool, candidates, pair, label), PRE_S + ring_s, [0])
        audio = audio[round(PRE_S * RATE):] * 10 ** (float(rng.uniform(-10, 0)) / 20)
        track += [audio, np.zeros(round(gap_s * RATE), np.float32)]
        rows.append({'onset_s': round(cursor, 4), 'pitch_classes': ' '.join(CLASS_NAMES[i] for i in np.flatnonzero(target)),
                     'kind': 'single' if pair is None else 'chord', 'notes': json.dumps(parts)})
        cursor += ring_s + gap_s
    audio = np.concatenate(track)
    audio *= .5 / np.max(np.abs(audio))
    REFERENCE.mkdir(parents=True, exist_ok=True)
    sf.write(REFERENCE / 'reference.wav', audio, RATE, subtype='PCM_24')
    with (REFERENCE / 'reference.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REFERENCE / 'manifest.json').write_text(json.dumps({
        'events': len(rows), 'kinds': dict(Counter(row['kind'] for row in rows)),
        'chords': dict(Counter(row['pitch_classes'] for row in rows if row['kind'] == 'chord')),
        'held_out_positions': sorted(TEST_POSITIONS), 'seed': args.seed, 'sample_rate': RATE,
        'construction': 'Real single A/C/D notes from held-out string/fret positions mixed in software; second note '
                        'within 10 ms of the first; each event rings 2 s, then 0.4 s silence.',
        'synthetic': True}, indent=2))
    print(f'Reference: {len(rows)} events, {len(audio) / RATE:.1f} s ->', REFERENCE.resolve())


def build_model(tf):
    inputs = tf.keras.Input((FRAMES // 2, 96, 1))
    hidden = inputs
    for filters in (8, 16, 24):
        hidden = tf.keras.layers.Conv2D(filters, (3, 5), padding='same', activation='relu')(hidden)
        hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
    hidden = tf.keras.layers.Dropout(.3)(tf.keras.layers.Flatten()(hidden))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(3)(hidden))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def train(tf, train_set, val_set, seed, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model(tf)
    rng = np.random.default_rng(seed)
    best, weights, wait, history = np.inf, None, 0, []
    for _ in range(epochs):
        result = model.fit(normalize(augment(train_set[0], rng)), train_set[1], batch_size=64, epochs=1, verbose=0,
                           validation_data=(normalize(val_set[0]), val_set[1])).history
        history.append(float(result['val_loss'][0]))
        if history[-1] < best - 1e-4:
            best, weights, wait = history[-1], model.get_weights(), 0
        else:
            wait += 1
            if wait >= 8:
                break
    model.set_weights(weights)
    return model, len(history), int(np.argmin(history)) + 1


def predict_sets(model, audio, onsets, offset):
    bands = band_db(np.concatenate([np.zeros(round(PRE_S * RATE), np.float32), audio, np.zeros(RATE, np.float32)]))
    windows = np.stack([window(bands, onset + offset) for onset in onsets])
    return 1 / (1 + np.exp(-model(normalize(windows), training=False).numpy())) >= .5


def set_name(row):
    return ' '.join(CLASS_NAMES[i] for i in np.flatnonzero(row)) or '-'


def run_training(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Choose a new output directory: {out}')
    rows = list(csv.DictReader((REFERENCE / 'reference.csv').open()))
    reference, rate = sf.read(REFERENCE / 'reference.wav', dtype='float32')
    assert rate == RATE
    truth = np.zeros((len(rows), 3), bool)
    for index, row in enumerate(rows):
        for name in row['pitch_classes'].split():
            truth[index, CLASS_NAMES.index(name)] = True
    onsets = np.array([float(row['onset_s']) for row in rows])
    kinds = np.array([row['kind'] for row in rows])
    pool = [pick for pick in load_pool(SEGMENT_S - PRE_S + .05) if not pick['test']]
    used = {part['pick'] for row in rows for part in json.loads(row['notes'])}
    assert not used & {pick['id'] for pick in pool}, 'reference notes leaked into training'
    rng = np.random.default_rng(args.seed)
    validation_ids = {pick['id'] for pick in pool if rng.random() < .2}
    train_pool = [pick for pick in pool if pick['id'] not in validation_ids]
    val_pool = [pick for pick in pool if pick['id'] in validation_ids]
    train_set = make_set(rng, train_pool, args.singles, args.chords, 6, [0, 1, 2])
    val_set = make_set(rng, val_pool, args.singles // 4, args.chords // 4, 3, [0])
    detected = [onset for onset, _ in detect_onsets(reference, DETECTOR_THRESHOLD)]
    out.mkdir(parents=True)
    report = {'reference': str(REFERENCE), 'events': len(rows), 'train_windows': len(train_set[1]),
              'validation_windows': len(val_set[1]), 'train_picks': len(train_pool), 'validation_picks': len(val_pool),
              'detector_threshold': DETECTOR_THRESHOLD, 'detected_onsets': len(detected), 'seeds': {},
              'limitations': ['Reference is synthetic: real notes mixed in software, not played chords.',
                              'Training and reference use the same mixing method; the real recorded reference is the honest test.',
                              'Validation uses other picks from training positions, so early stopping is mildly optimistic.',
                              'Pitch classes only; threshold 0.5 not tuned.']}
    table = []
    for seed in args.seeds:
        model, epochs, best = train(tf, train_set, val_set, seed, args.epochs)
        if seed == args.seeds[0]:
            model.save(out / 'float.keras')
        result = {'epochs': epochs, 'best_epoch': best, 'oracle': {}}
        for offset in TEST_OFFSETS_S:
            predicted = predict_sets(model, reference, onsets, offset)
            exact = np.all(predicted == truth, axis=1)
            entry = {'decision_ms': round((offset + FRAMES * HOP / RATE) * 1000), 'exact_set': float(exact.mean()),
                     'exact_single': float(exact[kinds == 'single'].mean()), 'exact_chord': float(exact[kinds == 'chord'].mean()),
                     'note_precision': float((predicted & truth).sum() / max(predicted.sum(), 1)),
                     'note_recall': float((predicted & truth).sum() / truth.sum())}
            for pair in PAIRS:
                mask = np.all(truth == np.isin(np.arange(3), pair), axis=1)
                entry[f'exact_{CLASS_NAMES[pair[0]]}{CLASS_NAMES[pair[1]]}'] = float(exact[mask].mean())
            result['oracle'][str(round(offset * 1000))] = entry
            if offset == 0.:
                for index, row in enumerate(rows):
                    table.append({'seed': seed, 'event': index, 'onset_s': row['onset_s'], 'true': set_name(truth[index]),
                                  'predicted_at_96ms': set_name(predicted[index])})
        if detected:
            predicted = predict_sets(model, reference, detected, 0.)
            remaining, correct, wrong = list(range(len(detected))), 0, 0
            for index, onset in enumerate(onsets):
                near = [j for j in remaining if abs(detected[j] - onset) <= MATCH_S]
                if not near:
                    continue
                match = min(near, key=lambda j: abs(detected[j] - onset))
                remaining.remove(match)
                correct += bool(np.all(predicted[match] == truth[index]))
                wrong += not np.all(predicted[match] == truth[index])
            result['detected'] = {'events_found': correct + wrong, 'exact_set': correct, 'wrong_set': wrong,
                                  'missed_events': len(rows) - correct - wrong,
                                  'extra_onsets_with_notes': int(sum(predicted[j].any() for j in remaining))}
        report['seeds'][str(seed)] = result
        print('SEED', seed, json.dumps(result), flush=True)
    for offset in TEST_OFFSETS_S:
        key = str(round(offset * 1000))
        report.setdefault('mean_oracle', {})[key] = {
            name: float(np.mean([report['seeds'][str(s)]['oracle'][key][name] for s in args.seeds]))
            for name in report['seeds'][str(args.seeds[0])]['oracle'][key]}
    (out / 'scores.json').write_text(json.dumps(report, indent=2))
    with (out / 'reference_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('MEAN', json.dumps(report['mean_oracle']), flush=True)
    print('Saved', out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('reference', 'train'))
    parser.add_argument('--out', default='artifacts/acd_chords_20261029')
    parser.add_argument('--seed', type=int, default=20261029)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--singles', type=int, default=400)
    parser.add_argument('--chords', type=int, default=1000)
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    build_reference(args) if args.command == 'reference' else run_training(args)


if __name__ == '__main__':
    main()
