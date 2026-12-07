#!/usr/bin/env python3
"""Event-gated detection of all 12 pitch classes: at each pick, report only the newly picked pitch classes.

One fret position per pitch class (never used by the ACD notes) is held out of training and forms a fixed test."""

import argparse
import csv
import gc
import json
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import train_acd_events as events
from compare_clean_data import read_audio
from event_midi_prototype import detect_onsets
from train_acd_chords import MAX_FRET_SPAN, load_pool
from train_acd_events import (ACD_V2_NOTES, CHORD_BALANCE_DB, CHORD_GAIN_DB, DETECTOR_THRESHOLD, DONT_CARE_BELOW_DB,
                              EVENT_AT_S, JITTER_S, MATCH_S, NOTE_NAMES, OPEN_MIDI, RATE, SHIFTS, TRAIN_NOISE_DB,
                              add_note, band_features, event_window, held_out_note_ids, load_noise, make_set,
                              merge_onsets, noise_bed, predict, to_input, train, window_rms)

TEST = Path('captures/all_classes_test_heldout_20261103/test.npz')
FULL_COVERAGE_TEST = Path('captures/all_classes_test_heldout_full_coverage_20261123/test.npz')
CHORD_TEST = Path('captures/all_classes_chord_test_random_sets_20261104/test.npz')
RANDOM_TEST = Path('captures/all_classes_random_note_count_test_v2_20261104/test.npz')
FULL_COVERAGE_RANDOM_TEST = Path('captures/all_classes_random_note_count_test_full_coverage_20261123/test.npz')
FIVE_NOTE = Path('captures/five_note_reference_20261028')
REFERENCE_TRACK = Path('recordings/realchords/pickup_long/referenceTrack.wav')
NOTES_ROOT = Path('recordings/realchords/pickup_long_notes')
THRESHOLDS = tuple(np.round(np.arange(.05, .81, .05), 2))
POSITION_SEED, TEST_SEED, TEST_NOISE_DB = 20261103, 103, -80.
TEST_MIX = {'single': 240, 'dyad': 360, 'staggered': 240, 'no_pick': 120}
FEATURES, POST_MS, PRE_MS = 'v1', 192, 96
CHORD_MIX = {'chord3': 4000, 'chord4': 4000, 'chord_then_note': 1000, 'chord_restrum': 1000, 'chord_ringing': 1000}
CHORD_TEST_MIX = {'chord3': 300, 'chord4': 300, 'chord_then_note': 150, 'chord_restrum': 150, 'chord_ringing': 100}
CHORD_TEST_SEED, CHORD_SET_SEED, CHORD_SET_TEST_SHARE = 105, 105, .2
RANDOM_TEST_SEED = 106
# Physical notes per event; voicings are uniform over everything playable (distinct strings, 5-fret hand span).
RANDOM_MIX = {1: 3500, 2: 3500, 3: 3500, 4: 3500}
RANDOM_TEST_MIX = {1: 200, 2: 400, 3: 400, 4: 400}
# With the random set covering standalone chords, only the ringing/re-strum interactions are kept from CHORD_MIX.
CHORD_INTERACTION_MIX = {'chord_then_note': 1500, 'chord_restrum': 1500, 'chord_ringing': 1500}
SPAN_BINS = ((0, 12), (13, 24), (25, 99))
# Hybrid standalone chords, same 12000-event budget as the unusual-chord run (chord-scale 1.5).
HYBRID_MIX = {'hybrid_unusual': 6000, 'hybrid_random': 3600, 'hybrid_common': 2400}
HYBRID_STRETCH_SHARE, HYBRID_MAX_REACH = .2, 7
COMMON_FAMILIES = {'major': (0, 4, 7), 'minor': (0, 3, 7), 'sus4': (0, 5, 7), 'sus2': (0, 2, 7), 'dim': (0, 3, 6),
                   'aug': (0, 4, 8), 'dom7': (0, 4, 7, 10), 'min7': (0, 3, 7, 10), 'maj7': (0, 4, 7, 11),
                   'm7b5': (0, 3, 6, 10), 'dim7': (0, 3, 6, 9), 'add9': (0, 2, 4, 7), '7sus4': (0, 5, 7, 10),
                   'minmaj7': (0, 3, 7, 11)}
COMMON_FAMILY_SETS = frozenset(frozenset((root + step) % 12 for step in steps)
                               for root in range(12) for steps in COMMON_FAMILIES.values())
# Major, minor, sus4, sus2, power, dominant 7, minor 7, major 7 (intervals from the root).
CHORD_TEMPLATES = ((0, 4, 7), (0, 3, 7), (0, 5, 7), (0, 2, 7), (0, 7), (0, 4, 7, 10), (0, 3, 7, 10), (0, 4, 7, 11))
CHORD_CLASS_SETS = tuple({(root + step) % 12 for step in template} for root in range(12) for template in CHORD_TEMPLATES)
COMMON_CHORD_SHARE, PINCH_SHARE, STRUM_FIRST_LOUDER = .25, 1 / 3, .75
# Most chord tones within 9 dB of the loudest; 20% of tones use the full 18 dB range (some become unscored).
AUDIBLE_BALANCE_DB, WIDE_BALANCE_SHARE = 9., .2
# Whole strum stays inside the detector's 80 ms merge, so it is one event.
PINCH_SPREAD_S, STRUM_SPREAD_S = (0., .002), (.01, .06)


def acd_v2_notes(require_s):
    pool = []
    for row in csv.DictReader(ACD_V2_NOTES.open()):
        audio = read_audio(ACD_V2_NOTES.parent / row['file'])
        shifted = [audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32) for cents, up, down in SHIFTS]
        onset, limit = float(row['onset_in_clip_s']), len(audio) / RATE - .02
        string, fret = int(row['string']), int(row['fret'])
        if limit - onset >= require_s:
            pool.append({'id': f'{ACD_V2_NOTES.parent / row["file"]}#0', 'audio': shifted, 'onset': onset, 'limit': limit,
                         'label': (OPEN_MIDI[string - 1] + fret) % 12, 'string': string, 'fret': fret,
                         'source': 'acd_v2_note', 'test': False})
    return pool


def five_note_reference():
    rows = list(csv.DictReader((FIVE_NOTE / 'reference.csv').open()))
    audio, rate = sf.read(FIVE_NOTE / 'reference.wav', dtype='float32')
    assert rate == RATE
    truth = np.zeros((len(rows), 12), dtype=bool)
    truth[np.arange(len(rows)), [int(row['midi']) % 12 for row in rows]] = True
    sources = {f'{NOTES_ROOT / row["source_file"]}#0' for row in rows}
    return rows, audio, truth, sources


def reference_track():
    """The recorded 5.4 s reference: one row per attack (on/repick), grouped within 50 ms."""
    audio = read_audio(REFERENCE_TRACK)
    attacks = sorted((float(row['time_s']), int(row['midi']) % 12, row['event'])
                     for row in csv.DictReader(REFERENCE_TRACK.with_suffix('.absolute.events.csv').open())
                     if row['event'] in ('on', 'repick'))
    rows, truth = [], []
    for time, pitch_class, kind in attacks:
        if rows and time - float(rows[-1]['onset_s']) <= MATCH_S:
            truth[-1][pitch_class] = True
            rows[-1]['note'] = ' '.join(NOTE_NAMES[i] for i in np.flatnonzero(truth[-1]))
            continue
        truth.append(np.zeros(12, dtype=bool))
        truth[-1][pitch_class] = True
        rows.append({'onset_s': str(time), 'note': NOTE_NAMES[pitch_class], 'section': kind})
    return rows, audio, np.array(truth)


def score_five_note(model, threshold, rows, audio, truth):
    onsets = np.array([float(row['onset_s']) for row in rows])
    predicted = predict(model, audio, onsets, threshold, FEATURES, POST_MS, pre_ms=PRE_MS)
    exact = np.all(predicted == truth, axis=1)
    detected = merge_onsets([onset for onset, _ in detect_onsets(audio, DETECTOR_THRESHOLD)])
    found = predict(model, audio, detected, threshold, FEATURES, POST_MS, pre_ms=PRE_MS) if detected else np.zeros((0, 12), bool)
    remaining, hits = list(range(len(detected))), []
    for index, onset in enumerate(onsets):
        near = [j for j in remaining if abs(detected[j] - onset) <= MATCH_S]
        if near:
            match = min(near, key=lambda j: abs(detected[j] - onset))
            remaining.remove(match)
            hits.append((index, match))
    name = lambda row: ' '.join(NOTE_NAMES[i] for i in np.flatnonzero(row)) or '-'
    return {'correct': int(exact.sum()), 'events': len(rows),
            'exact_by_section': {s: f'{int(exact[[r["section"] == s for r in rows]].sum())}/'
                                    f'{sum(r["section"] == s for r in rows)}' for s in dict.fromkeys(r['section'] for r in rows)},
            'wrong': [(row['onset_s'], row['note'], name(predicted[i])) for i, row in enumerate(rows) if not exact[i]],
            'pipeline': {'detected': len(hits), 'missed': len(rows) - len(hits),
                         'exact_when_detected': int(sum(np.all(found[j] == truth[i]) for i, j in hits)),
                         'extra_detections_reporting_notes': [(round(detected[j], 2), name(found[j]))
                                                              for j in remaining if found[j].any()]}}


def split(full_coverage=False):
    """(train notes, held-out test notes); review exclusions are applied by load_pool."""
    held_acd = held_out_note_ids()
    five_note_sources = five_note_reference()[3]
    picks = [p for p in load_pool(.55, all_classes=True) + acd_v2_notes(.55) if p['id'] not in five_note_sources]
    acd_positions = {(p['string'], p['fret']) for p in picks if p['source'] in ('acd_note', 'acd_v2_note')}
    rng = np.random.default_rng(POSITION_SEED)
    test_positions = set()
    for pitch_class in range(12):
        options = sorted({(p['string'], p['fret']) for p in picks if p['label'] == pitch_class
                          and p['source'] in ('sustained_full', 'repick_clip')} - acd_positions)
        test_positions.add(options[int(rng.integers(len(options)))])
    if full_coverage:
        # Positions whose absolute MIDI pitch exists nowhere else in the pool stay in training; hold out only take p2.
        other_midis = {OPEN_MIDI[p['string'] - 1] + p['fret'] for p in picks
                       if (p['string'], p['fret']) not in test_positions}
        clip_split_positions = {pos for pos in test_positions if OPEN_MIDI[pos[0] - 1] + pos[1] not in other_midis}
        in_test = lambda p: (((p['string'], p['fret']) in test_positions - clip_split_positions)
                             or ((p['string'], p['fret']) in clip_split_positions
                                 and p['id'].rsplit('#', 1)[0].endswith('_p2.wav')))
        test = [p for p in picks if in_test(p)]
        train_notes = [p for p in picks if not in_test(p)
                       and not (p['source'] == 'acd_note' and Path(p['id'].split('#')[0]).stem in held_acd)]
        assert not ({p['id'].rsplit('#', 1)[0] for p in train_notes} & {p['id'].rsplit('#', 1)[0] for p in test})
        assert ({OPEN_MIDI[p['string'] - 1] + p['fret'] for p in picks}
                == {OPEN_MIDI[p['string'] - 1] + p['fret'] for p in train_notes})
    else:
        test = [p for p in picks if (p['string'], p['fret']) in test_positions]
        train_notes = [p for p in picks if (p['string'], p['fret']) not in test_positions
                       and not (p['source'] == 'acd_note' and Path(p['id'].split('#')[0]).stem in held_acd)]
    assert all(p['source'] in ('sustained_full', 'repick_clip') for p in test)
    return train_notes, test, sorted(test_positions)


def build_test(full_coverage=False):
    target_path = FULL_COVERAGE_TEST if full_coverage else TEST
    if target_path.exists():
        raise ValueError(f'Refusing to overwrite {target_path}')
    train_notes, test, positions = split(full_coverage=full_coverage)
    events.CLASS_BALANCED = True
    rng = np.random.default_rng(TEST_SEED)
    table = events.partner_table(test)
    noise = load_noise('reference')
    audio, labels, kinds = [], [], []
    for kind, count in TEST_MIX.items():
        for _ in range(count):
            clip, target = events.build_event(rng, test, table, kind, [0], 'realistic', output_mode='all')
            clip = clip + noise_bed(rng, noise, len(clip), TEST_NOISE_DB)
            audio.append(clip[round((events.EVENT_AT_S - .3) * RATE):])
            labels.append(target)
            kinds.append(kind)
    target_path.parent.mkdir(parents=True)
    np.savez_compressed(target_path, audio=np.stack(audio), labels=np.stack(labels), kinds=np.array(kinds))
    train_pos = {(p['string'], p['fret']) for p in train_notes}
    (target_path.parent / 'manifest.json').write_text(json.dumps({
        'split_mode': 'full_coverage' if full_coverage else 'legacy_position_holdout',
        'events': dict(Counter(kinds)), 'seed': TEST_SEED, 'event_at_s': .3,
        'held_out_positions': [{'string': s, 'fret': f, 'note': f'{NOTE_NAMES[(OPEN_MIDI[s - 1] + f) % 12]}'
                                                               f'{(OPEN_MIDI[s - 1] + f) // 12 - 1}',
                                'holdout': 'take_p2_only' if (s, f) in train_pos else 'full_position'}
                               for s, f in positions],
        'held_out_picks': len(test),
        'synthesis': 'train_acd_events realistic chords and staggered notes from the held-out pool only; '
                     'pitch class drawn uniformly',
        'noise': f'steady hiss, reference half of the noise spectrum, {TEST_NOISE_DB} dBFS',
        'labels': '12 pitch classes C..B: 1 new, 0 absent, -1 note >12 dB quieter (not scored)'}, indent=2))
    print('Saved', target_path.resolve(), dict(Counter(kinds)), 'positions', positions)


def score_test(probability, threshold, labels, kinds):
    predicted = probability >= threshold
    exact = np.all((predicted == (labels > .5)) | (labels < 0), axis=1)
    singles = kinds == 'single'
    truth_class = labels[singles].argmax(1)
    single_ok = exact[singles]
    return {'exact': float(exact.mean()),
            'exact_by_kind': {kind: float(exact[kinds == kind].mean()) for kind in sorted(set(kinds))},
            'single_exact_by_class': {NOTE_NAMES[c]: float(single_ok[truth_class == c].mean()) for c in range(12)},
            'false_notes_on_no_pick': int(predicted[kinds == 'no_pick'].sum()),
            'single_confusions': dict(Counter(
                f'{NOTE_NAMES[t]}->{" ".join(NOTE_NAMES[i] for i in np.flatnonzero(p)) or "-"}'
                for t, p, ok in zip(truth_class, predicted[singles], single_ok) if not ok).most_common(12))}


def build_voicing_index(pool, allowed_sets=None):
    by_position = {}
    for pick in pool:
        by_position.setdefault((pick['string'], pick['fret']), []).append(pick)
    positions = [(key, picks[0]) for key, picks in by_position.items()]
    index = {}
    for size in (3, 4):
        for combo in combinations(positions, size):
            picks = [item[1] for item in combo]
            if len({pick['string'] for pick in picks}) != size:
                continue
            frets = [pick['fret'] for pick in picks if pick['fret'] > 0]
            if len(frets) > 1 and max(frets) - min(frets) > MAX_FRET_SPAN:
                continue
            pitch_classes = frozenset(pick['label'] for pick in picks)
            if len(pitch_classes) != size or (allowed_sets is not None and pitch_classes not in allowed_sets):
                continue
            index.setdefault(pitch_classes, []).append(tuple(item[0] for item in combo))
    return index, by_position


def partition_chord_sets(voicing_index):
    feasible = set(voicing_index)
    rng = np.random.default_rng(CHORD_SET_SEED)
    test_sets = set()
    for size in (3, 4):
        unusual = sorted(class_set for class_set in feasible
                         if len(class_set) == size and class_set not in CHORD_CLASS_SETS)
        rng.shuffle(unusual)
        test_sets.update(unusual[:max(1, round(len(unusual) * CHORD_SET_TEST_SHARE))])
    return feasible - test_sets, test_sets


def draw_chord_voicing(rng, voicing_index, by_position, allowed_sets, size, min_duration=0.):
    candidates = [class_set for class_set in allowed_sets if len(class_set) == size and class_set in voicing_index
                  and any(all(any(p['limit'] - p['onset'] > min_duration for p in by_position[key])
                              for key in option) for option in voicing_index[class_set])]
    common = [class_set for class_set in candidates if class_set in CHORD_CLASS_SETS]
    unusual = [class_set for class_set in candidates if class_set not in CHORD_CLASS_SETS]
    if common and unusual:
        candidates = common if rng.random() < COMMON_CHORD_SHARE else unusual
    elif common:
        candidates = common
    if not candidates:
        raise RuntimeError(f'No playable {size}-pitch-class chord in this pool')
    target_set = candidates[int(rng.integers(len(candidates)))]
    positions = [option for option in voicing_index[target_set]
                 if all(any(p['limit'] - p['onset'] > min_duration for p in by_position[key])
                        for key in option)]
    selected = positions[int(rng.integers(len(positions)))]
    return [pick_one(rng, [p for p in by_position[key] if p['limit'] - p['onset'] > min_duration])
            for key in selected]


def add_strum(rng, audio, notes, at_s, end, shift, gain, target):
    """Pinch (0-2 ms) or strum (10-60 ms in string order); quiet tones (>12 dB below the loudest) are not scored."""
    pinch = rng.random() < PINCH_SHARE
    if pinch:
        order = [notes[i] for i in rng.permutation(len(notes))]
    else:
        order = sorted(notes, key=lambda p: p['string'], reverse=bool(rng.random() < .5))
    offsets = np.concatenate([[0.], np.sort(rng.uniform(0, rng.uniform(*(PINCH_SPREAD_S if pinch else STRUM_SPREAD_S)),
                                                        len(order) - 1))])
    shifts = [shift() for _ in order]
    base = gain()
    louder_first = not pinch and rng.random() < STRUM_FIRST_LOUDER
    reference = window_rms(order[0], shifts[0])
    levels = []
    for index, (pick, pick_shift) in enumerate(zip(order, shifts)):
        spread = CHORD_BALANCE_DB if rng.random() < WIDE_BALANCE_SHARE else AUDIBLE_BALANCE_DB
        relative = 0. if index == 0 and louder_first else -float(rng.uniform(0, spread))
        if louder_first and index:
            relative = min(relative, -1.)
        gain_db = float(np.clip(20 * np.log10(reference / window_rms(pick, pick_shift)) + base + relative, *CHORD_GAIN_DB))
        add_note(audio, pick, at_s + offsets[index], end, pick_shift, gain_db)
        levels.append(20 * np.log10(window_rms(pick, pick_shift)) + gain_db)
    loudest = max(levels)
    for pick, level in zip(order, levels):
        if loudest - level <= DONT_CARE_BELOW_DB:
            target[pick['label']] = 1
        elif target[pick['label']] != 1:
            target[pick['label']] = -1
    return {'style': 'pinch' if pinch else 'strum', 'spread_ms': float(offsets[-1] * 1000), 'order': order,
            'relative_db': [float(level - loudest) for level in levels]}


def build_chord_event(rng, pool, by_position, voicing_index, allowed_sets, kind, shifts, tail=.5):
    audio = np.zeros(round((EVENT_AT_S + tail) * RATE), np.float32)
    end = len(audio) / RATE
    gain = lambda: float(rng.uniform(-6, 0))
    shift = lambda: int(rng.choice(shifts))
    target = np.zeros(12, np.float32)
    size = {'chord3': 3, 'chord4': 4}.get(kind, int(rng.integers(3, 5)))
    if kind in ('chord3', 'chord4'):
        voicing = draw_chord_voicing(rng, voicing_index, by_position, allowed_sets, size)
        add_strum(rng, audio, voicing, EVENT_AT_S, end, shift, gain, target)
        return audio, target
    gap = float(rng.uniform(.25, 2.))
    min_duration = gap if kind == 'chord_restrum' else gap + .4
    ringing = draw_chord_voicing(rng, voicing_index, by_position, allowed_sets, size, min_duration)
    if kind == 'chord_restrum':
        add_strum(rng, audio, ringing, EVENT_AT_S - gap, EVENT_AT_S, shift, gain, np.zeros(12, np.float32))
        again = [pick_one(rng, by_position[(p['string'], p['fret'])]) for p in ringing]
        add_strum(rng, audio, again, EVENT_AT_S, end, shift, gain, target)
        return audio, target
    if kind == 'chord_ringing':
        add_strum(rng, audio, ringing, EVENT_AT_S - gap, end, shift, gain, np.zeros(12, np.float32))
        return audio, target
    # chord_then_note: a new pick on a free string, or on a chord string (which stops that string's ringing note).
    free = [p for p in pool if all(p['string'] != r['string'] for r in ringing)]
    replace = not free or rng.random() < .5
    new = pick_one(rng, [p for p in pool if p['string'] in {r['string'] for r in ringing}] if replace else free)
    kept = [r for r in ringing if r['string'] != new['string']]
    add_strum(rng, audio, kept, EVENT_AT_S - gap, end, shift, gain, np.zeros(12, np.float32))
    for stopped in (r for r in ringing if r['string'] == new['string']):
        add_note(audio, stopped, EVENT_AT_S - gap, EVENT_AT_S, shift(), gain())
    add_note(audio, new, EVENT_AT_S, end, shift(), gain())
    target[new['label']] = 1
    return audio, target


def pick_one(rng, items):
    return items[int(rng.integers(len(items)))]


def make_chord_set(rng, pool, mix, scale, windows_per_event, shifts, noise, allowed_sets,
                   noise_db=TRAIN_NOISE_DB, jitter=True):
    voicing_index, by_position = build_voicing_index(pool, allowed_sets)
    x, y, kinds = [], [], []
    for kind, count in mix.items():
        for _ in range(max(1, round(count * scale))):
            audio, target = build_chord_event(rng, pool, by_position, voicing_index, allowed_sets, kind, shifts)
            level = float(rng.uniform(*noise_db)) if isinstance(noise_db, tuple) else noise_db
            audio = audio + noise_bed(rng, noise, len(audio), level)
            bands = band_features(audio[round((EVENT_AT_S - .3) * RATE):], FEATURES)
            for _ in range(windows_per_event):
                x.append(event_window(bands, .3, float(rng.uniform(*JITTER_S)) if jitter else 0., POST_MS))
                y.append(target)
                kinds.append(kind)
    return np.stack(x), np.stack(y), np.array(kinds)


def build_random_voicing_index(pool, excluded_sets=frozenset()):
    by_position = {}
    for pick in pool:
        by_position.setdefault((pick['string'], pick['fret']), []).append(pick)
    positions = sorted(by_position)
    index = {}
    for size in range(1, 5):
        for selected in combinations(positions, size):
            if len({string for string, _ in selected}) != size:
                continue
            frets = [fret for _, fret in selected if fret > 0]
            if len(frets) > 1 and max(frets) - min(frets) > MAX_FRET_SPAN:
                continue
            if frozenset((OPEN_MIDI[string - 1] + fret) % 12 for string, fret in selected) in excluded_sets:
                continue
            index.setdefault(size, []).append(selected)
    return index, by_position


def draw_random_voicing(rng, index, by_position, size):
    choices = index.get(size, [])
    if not choices:
        raise RuntimeError(f'No playable {size}-note voicings in this pool')
    selected = choices[int(rng.integers(len(choices)))]
    return [pick_one(rng, by_position[position]) for position in selected]


def build_random_event(rng, index, by_position, size, shifts):
    audio = np.zeros(round((EVENT_AT_S + .5) * RATE), np.float32)
    target = np.zeros(12, np.float32)
    voicing = draw_random_voicing(rng, index, by_position, size)
    gain = lambda: float(rng.uniform(-6, 0))
    shift = lambda: int(rng.choice(shifts))
    add_strum(rng, audio, voicing, EVENT_AT_S, len(audio) / RATE, shift, gain, target)
    pitches = [OPEN_MIDI[pick['string'] - 1] + pick['fret'] for pick in voicing]
    return audio, target, len({pitch % 12 for pitch in pitches}), max(pitches) - min(pitches)


def make_random_set(rng, pool, mix, scale, windows_per_event, shifts, noise,
                    noise_db=TRAIN_NOISE_DB, jitter=True, excluded_sets=frozenset()):
    index, by_position = build_random_voicing_index(pool, excluded_sets)
    x, y, kinds, physical_counts, class_counts, spans = [], [], [], [], [], []
    for size, count in mix.items():
        for _ in range(max(1, round(count * scale))):
            audio, target, class_count, span = build_random_event(rng, index, by_position, size, shifts)
            level = float(rng.uniform(*noise_db)) if isinstance(noise_db, tuple) else noise_db
            audio += noise_bed(rng, noise, len(audio), level)
            bands = band_features(audio[round((EVENT_AT_S - .3) * RATE):], FEATURES)
            for _ in range(windows_per_event):
                x.append(event_window(bands, .3, float(rng.uniform(*JITTER_S)) if jitter else 0., POST_MS))
                y.append(target)
                kinds.append(f'{size}_notes')
                physical_counts.append(size)
                class_counts.append(class_count)
                spans.append(span)
    return (np.stack(x), np.stack(y), np.array(kinds), np.array(physical_counts),
            np.array(class_counts), np.array(spans))


def chord_set_partition(full_pool):
    """Train/held-out chord sets, checked against the persisted chord-test manifest."""
    voicings, _ = build_voicing_index(full_pool)
    train_sets, test_sets = partition_chord_sets(voicings)
    manifest = json.loads((CHORD_TEST.parent / 'manifest.json').read_text())
    saved = {frozenset(s) for sets in manifest['held_out_unusual_class_sets'].values() for s in sets}
    if saved != test_sets:
        raise RuntimeError('Chord-set partition differs from the saved chord test manifest')
    return train_sets, test_sets


def build_hybrid_index(pool, excluded_sets):
    by_position = {}
    for pick in pool:
        by_position.setdefault((pick['string'], pick['fret']), []).append(pick)
    voicings = []
    for size in (3, 4):
        for selected in combinations(sorted(by_position), size):
            if len({string for string, _ in selected}) != size:
                continue
            frets = [fret for _, fret in selected if fret > 0]
            reach = max(frets) - min(frets) if len(frets) > 1 else 0
            pitches = [OPEN_MIDI[string - 1] + fret for string, fret in selected]
            classes = frozenset(pitch % 12 for pitch in pitches)
            if reach > HYBRID_MAX_REACH or len(classes) < 3 or classes in excluded_sets:
                continue
            voicings.append({'positions': selected, 'classes': classes, 'reach': reach,
                             'stretch': reach > MAX_FRET_SPAN, 'mean_pitch': float(np.mean(pitches)),
                             'span': max(pitches) - min(pitches)})
    edges = np.quantile([v['mean_pitch'] for v in voicings], [1 / 3, 2 / 3])
    random_strata, by_set = {}, {'hybrid_unusual': {}, 'hybrid_common': {}}
    for v in voicings:
        v['register'] = ('low', 'mid', 'high')[int(np.searchsorted(edges, v['mean_pitch'], side='right'))]
        v['spread'] = next(f'{low}-{high}' for low, high in SPAN_BINS if low <= v['span'] <= high)
        random_strata.setdefault(len(v['positions']), {}).setdefault((v['register'], v['spread']), []).append(v)
        category = 'hybrid_common' if v['classes'] in COMMON_FAMILY_SETS else 'hybrid_unusual'
        by_set[category].setdefault(len(v['classes']), {}).setdefault(v['classes'], []).append(v)
    return {'random': random_strata, **by_set}, by_position


def choose_voicing(rng, options):
    notes = pick_one(rng, sorted({len(v['positions']) for v in options}))
    options = [v for v in options if len(v['positions']) == notes]
    register = pick_one(rng, sorted({v['register'] for v in options}))
    options = [v for v in options if v['register'] == register]
    stretched = [v for v in options if v['stretch']]
    normal = [v for v in options if not v['stretch']]
    return pick_one(rng, stretched if stretched and (not normal or rng.random() < HYBRID_STRETCH_SHARE) else normal)


def draw_hybrid_voicing(rng, index, category):
    """Deliberate categories: uniform 3/4 classes, then set, register, reach. Random: uniform over register x spread."""
    if category == 'hybrid_random':
        strata = index['random'][int(rng.integers(3, 5))]
        return choose_voicing(rng, strata[pick_one(rng, sorted(strata))])
    sizes = index[category]
    sets = sizes[pick_one(rng, sorted(sizes))]
    return choose_voicing(rng, sets[pick_one(rng, sorted(sets, key=sorted))])


def build_hybrid_event(rng, index, by_position, category, shifts, excluded_sets, tail=.5):
    gain = lambda: float(rng.uniform(-6, 0))
    shift = lambda: int(rng.choice(shifts))
    for rejected in range(100):
        audio = np.zeros(round((EVENT_AT_S + tail) * RATE), np.float32)
        target = np.zeros(12, np.float32)
        voicing = draw_hybrid_voicing(rng, index, category)
        notes = [pick_one(rng, by_position[position]) for position in voicing['positions']]
        info = add_strum(rng, audio, notes, EVENT_AT_S, len(audio) / RATE, shift, gain, target)
        # Masking a quiet tone can leave a held-out chord-test set as the scored positives.
        if frozenset(np.flatnonzero(target == 1).tolist()) not in excluded_sets:
            return audio, target, voicing, info, rejected
    raise RuntimeError('Could not draw an event outside the held-out chord sets')


def make_hybrid_set(rng, pool, scale, windows_per_event, shifts, noise, train_sets, excluded_sets,
                    noise_db=TRAIN_NOISE_DB):
    index, by_position = build_hybrid_index(pool, excluded_sets)
    voicing_index, chord_positions = build_voicing_index(pool, train_sets)
    x, y, kinds, stats = [], [], [], Counter()
    for kind, count in {**HYBRID_MIX, **CHORD_INTERACTION_MIX}.items():
        for _ in range(max(1, round(count * scale))):
            if kind in HYBRID_MIX:
                audio, target, voicing, _, rejected = build_hybrid_event(rng, index, by_position, kind, shifts,
                                                                         excluded_sets)
                stats.update([f'{kind}/classes={len(voicing["classes"])}', f'{kind}/notes={len(voicing["positions"])}',
                              f'{kind}/register={voicing["register"]}', f'{kind}/span={voicing["spread"]}',
                              f'{kind}/stretch={voicing["stretch"]}'])
            else:
                for rejected in range(100):
                    audio, target = build_chord_event(rng, pool, chord_positions, voicing_index, train_sets, kind,
                                                      shifts)
                    if frozenset(np.flatnonzero(target == 1).tolist()) not in excluded_sets:
                        break
            stats[f'{kind}/rejected_masked_overlap'] += rejected
            stats[f'{kind}/scored_classes={int((target == 1).sum())}'] += 1
            level = float(rng.uniform(*noise_db)) if isinstance(noise_db, tuple) else noise_db
            audio = audio + noise_bed(rng, noise, len(audio), level)
            bands = band_features(audio[round((EVENT_AT_S - .3) * RATE):], FEATURES)
            for _ in range(windows_per_event):
                x.append(event_window(bands, .3, float(rng.uniform(*JITTER_S)), POST_MS))
                y.append(target)
                kinds.append(kind)
    return np.stack(x), np.stack(y), np.array(kinds), dict(sorted(stats.items()))


HARMONY_EVENTS = {'single': 20, 'dyad': 25, 'chord': 35, 'chord_then_note': 8,
                  'chord_restrum': 7, 'no_pick': 5}
# Added on top of HARMONY_EVENTS (percent of the base total) so the base scenes stay identical.
RINGING_EVENTS = {'note_then_note': 8, 'note_restrum': 4}
MEMBER_REPICK_EVENTS = {'dyad_member_repick': 4, 'chord_member_repick': 4}
MUTED_EVENTS = {'muted_pick': 2, 'muted_over_ringing': 2}
# Strums over five or six strings with doubled notes; half are re-strums over the ringing chord.
FULL_STRUM_EVENTS = {'full_strum': 6, 'full_restrum': 6}
FULL_STRUM_GAP_S, FULL_STRUM_WINDOW_FRETS = (.15, 1.2), 3
FULL_DRONE_SHARE, FULL_PARTIAL_SHARE, FULL_CHANGE_SHARE = .3, .3, .35
# Experimental: a note changed without a pick (hammer-on/pull-off) while other strings ring.
LEGATO_EVENTS = {'chord_legato': 3}
LEGATO_SKIP_S, LEGATO_QUIETER_DB = .04, (3., 9.)
MUTED_SOURCE = Path('recordings/muted.wav')
MUTED_LABELS = Path('artifacts/muted_labels_20261125')
# Picks at or after this time are validation only; train crops end 0.3 s before it.
MUTED_VALIDATION_FROM_S = 51.9
RINGING_GAP_S = (.15, 1.5)
HARMONY_SPLITS = (('train', 400, 29300, 4, (0, 1, 2)),
                  ('validation', 401, 3664, 2, (0,)))
HARMONY_FAMILIES = {
    'major': (30, ((0, 4, 7),)), 'minor': (25, ((0, 3, 7),)),
    'dom7': (12, ((0, 4, 7, 10),)), 'min7': (8, ((0, 3, 7, 10),)),
    'maj7': (6, ((0, 4, 7, 11),)), 'sus': (5, ((0, 2, 7), (0, 5, 7))),
    'add9': (4, ((0, 2, 4, 7), (0, 2, 3, 7))),
    'sixth': (3, ((0, 4, 7, 9), (0, 3, 7, 9))),
    'diminished': (3, ((0, 3, 6), (0, 3, 6, 10), (0, 3, 6, 9))),
    'aug_minmaj7': (2, ((0, 4, 8), (0, 3, 7, 11))),
    'extensions': (2, ((0, 5, 7, 10), (0, 2, 4, 10), (0, 2, 3, 10),
                        (0, 2, 4, 11), (0, 2, 5, 10), (0, 4, 9, 10)))
}
HARMONY_INTERVALS = {'fourth_fifth': (35, (5, 7)), 'third': (30, (3, 4)),
                     'octave': (10, (0,)), 'sixth': (10, (8, 9)),
                     'seventh': (7, (10, 11)), 'second': (5, (1, 2)),
                     'tritone': (3, (6,))}


def weighted_key(rng, weights):
    keys = list(weights)
    return keys[int(rng.choice(len(keys), p=np.array(list(weights.values())) / sum(weights.values())))]


def load_muted_picks():
    """Confirmed muted picks as (train, validation) note pools; each crop stops before the next detection."""
    import hashlib
    manifest = json.loads((MUTED_LABELS / 'manifest.json').read_text())
    if hashlib.sha256(MUTED_SOURCE.read_bytes()).hexdigest() != manifest['source_sha256']:
        raise ValueError(f'{MUTED_SOURCE} does not match the confirmed labels')
    audio = read_audio(MUTED_SOURCE)
    picks = list(csv.DictReader((MUTED_LABELS / 'labels.csv').open()))
    assert all(row['status'] == 'confirmed' and row['event'] == 'muted_pick' for row in picks)
    boundaries = sorted(float(row['time_s']) for row in picks + list(csv.DictReader((MUTED_LABELS / 'excluded.csv').open())))
    pools = {'train': [], 'validation': []}
    for row in picks:
        time = float(row['time_s'])
        split = 'validation' if time >= MUTED_VALIDATION_FROM_S else 'train'
        later = [b for b in boundaries if b > time + 1e-6]
        end = min([time + .5, (later[0] - .01) if later else len(audio) / RATE]
                  + ([MUTED_VALIDATION_FROM_S - .3] if split == 'train' else []))
        crop = audio[round((time - .05) * RATE):round(end * RATE)]
        if end - time < .1:
            continue
        pools[split].append({'id': f'{MUTED_SOURCE}#{row["id"]}', 'audio': [crop] * len(SHIFTS), 'onset': .05,
                             'limit': len(crop) / RATE, 'time_s': time})
    return pools['train'], pools['validation']


def harmony_counts(total, ringing=False, member_repick=0., muted=False, extra=None):
    counts = {kind: total * weight // 100 for kind, weight in HARMONY_EVENTS.items()}
    remainder = sorted(counts, key=lambda kind: -(total * HARMONY_EVENTS[kind] % 100))
    for kind in remainder[:total - sum(counts.values())]:
        counts[kind] += 1
    if ringing:
        counts.update({kind: total * weight // 100 for kind, weight in RINGING_EVENTS.items()})
    if member_repick:
        scale = float(member_repick)
        counts.update({kind: round(total * weight * scale) // 100 for kind, weight in MEMBER_REPICK_EVENTS.items()})
    if muted:
        events = muted if isinstance(muted, dict) else MUTED_EVENTS
        counts.update({kind: round(total * weight) // 100 for kind, weight in events.items()})
    for kind, weight in (extra or {}).items():
        counts[kind] = round(total * weight) // 100
    return counts


def build_harmony_index(pool, excluded_sets):
    hybrid, by_position = build_hybrid_index(pool, excluded_sets)
    chord_sets = {}
    for strata in hybrid['random'].values():
        for options in strata.values():
            for voicing in options:
                chord_sets.setdefault(voicing['classes'], []).append(voicing)
    families = {}
    for family, (_, templates) in HARMONY_FAMILIES.items():
        families[family] = []
        for template in templates:
            roots = {}
            for root in range(12):
                classes = frozenset((root + step) % 12 for step in template)
                if classes in chord_sets:
                    roots[root] = chord_sets[classes]
            if not roots:
                raise RuntimeError(f'No available voicings for {family}: {template}')
            families[family].append(roots)
    physical, _ = build_random_voicing_index(pool)
    intervals = {name: {} for name in HARMONY_INTERVALS}
    for positions in physical[2]:
        pitches = sorted(OPEN_MIDI[string - 1] + fret for string, fret in positions)
        distance = pitches[1] - pitches[0]
        if not distance:
            continue
        for name, (_, steps) in HARMONY_INTERVALS.items():
            if distance % 12 in steps:
                intervals[name].setdefault(pitches[0] % 12, []).append(positions)
    if not all(intervals.values()):
        raise RuntimeError('A requested interval family has no playable voicings')
    return families, intervals, by_position


def draw_harmony_chord(rng, families, by_position, min_duration=0.):
    family = weighted_key(rng, {name: spec[0] for name, spec in HARMONY_FAMILIES.items()})
    roots = pick_one(rng, families[family])
    root = pick_one(rng, sorted(roots))
    options = roots[root]
    if min_duration:
        options = [voicing for voicing in options if all(
            any(pick['limit'] - pick['onset'] > min_duration for pick in by_position[position])
            for position in voicing['positions'])]
    if not options:
        return None
    voicing = choose_voicing(rng, options)
    notes = [pick_one(rng, [pick for pick in by_position[position]
                           if pick['limit'] - pick['onset'] > min_duration])
             for position in voicing['positions']]
    return notes, family, root


def draw_full_voicing(rng, families, by_position, min_duration=0.):
    """Five or six strings in one hand position sounding a common chord; some strings may be open drones."""
    family = weighted_key(rng, {name: spec[0] for name, spec in HARMONY_FAMILIES.items()})
    roots = pick_one(rng, families[family])
    classes = roots[pick_one(rng, sorted(roots))][0]['classes']
    base = int(rng.integers(0, 12 - FULL_STRUM_WINDOW_FRETS))
    drone = bool(rng.random() < FULL_DRONE_SHARE)
    usable = lambda position: [p for p in by_position.get(position, ()) if p['limit'] - p['onset'] > min_duration]
    notes = []
    for string in range(1, 7):
        if drone and rng.random() < .5 and usable((string, 0)):
            notes.append(pick_one(rng, usable((string, 0))))
            continue
        options = [(string, fret) for fret in (0, *range(max(base, 1), base + FULL_STRUM_WINDOW_FRETS + 1))
                   if (OPEN_MIDI[string - 1] + fret) % 12 in classes and usable((string, fret))]
        if options:
            notes.append(pick_one(rng, usable(pick_one(rng, options))))
    sounding = {note['label'] for note in notes}
    if len(notes) < 5 or not 3 <= len(sounding) <= 5:
        return None
    return notes, [f'family={family}', f'drone={drone}', f'strings={len(notes)}', f'classes={len(sounding)}']


def adjacent_strings(rng, notes):
    """Three or more neighbouring strings of a voicing, as hit by a partial strum."""
    ordered = sorted(notes, key=lambda note: note['string'])
    size = int(rng.integers(3, len(ordered)))
    start = int(rng.integers(0, len(ordered) - size + 1))
    return ordered[start:start + size]


def make_harmony_set(rng, pool, total, windows_per_event, shifts, noise, excluded_sets, *, detune=False,
                     ringing=False, member_repick=False, muted_pool=None, muted_events=None, extra_events=None,
                     ringing_sink=None):
    if muted_pool is not None and (detune or not muted_pool):
        raise ValueError('Muted scenes need a non-empty pool and no detuning')
    families, intervals, by_position = build_harmony_index(pool, excluded_sets)
    classes = {label: [pick for pick in pool if pick['label'] == label] for label in range(12)}
    if not all(classes.values()):
        raise RuntimeError('Common-harmony pool must contain all twelve pitch classes')
    windows, targets, kinds, stats = [], [], [], Counter()
    gain = lambda: float(rng.uniform(-6, 0))

    def shift():
        drawn = int(rng.choice(shifts))
        return drawn if detune else 0

    muted = (muted_events or MUTED_EVENTS) if muted_pool is not None else False
    for kind, count in harmony_counts(total, ringing, member_repick, muted, extra_events).items():
        for _ in range(count):
            for attempt in range(200):
                audio = np.zeros(round((EVENT_AT_S + .5) * RATE), np.float32)
                target = np.zeros(12, np.float32)
                metadata = []
                voices = None
                if kind == 'single':
                    label = int(rng.integers(12))
                    pick = pick_one(rng, classes[label])
                    add_note(audio, pick, EVENT_AT_S, len(audio) / RATE, shift(), gain())
                    target[label] = 1
                    metadata = [f'single/class={NOTE_NAMES[label]}']
                elif kind == 'dyad':
                    interval = weighted_key(rng, {name: spec[0] for name, spec in HARMONY_INTERVALS.items()})
                    roots = intervals[interval]
                    positions = pick_one(rng, roots[pick_one(rng, sorted(roots))])
                    notes = [pick_one(rng, by_position[position]) for position in positions]
                    add_strum(rng, audio, notes, EVENT_AT_S, len(audio) / RATE, shift, gain, target)
                    metadata = [f'dyad/interval={interval}']
                elif kind in RINGING_EVENTS:
                    gap = float(rng.uniform(*RINGING_GAP_S))
                    options = [pick for pick in classes[int(rng.integers(12))] if pick['limit'] - pick['onset'] > gap + .4]
                    if not options:
                        continue
                    ringing_pick = pick_one(rng, options)
                    if kind == 'note_restrum':
                        new = pick_one(rng, by_position[(ringing_pick['string'], ringing_pick['fret'])])
                    else:
                        other = [label for label in range(12) if label != ringing_pick['label']]
                        new = pick_one(rng, classes[other[int(rng.integers(len(other)))]])
                    same_string = new['string'] == ringing_pick['string']
                    # A new pick on the same string stops the ringing note.
                    end = len(audio) / RATE
                    voices = [(ringing_pick, EVENT_AT_S - gap, EVENT_AT_S if same_string else end, shift(), gain()),
                              (new, EVENT_AT_S, end, shift(), gain())]
                    for voice in voices:
                        add_note(audio, *voice)
                    target[new['label']] = 1
                    metadata = [f'{kind}/same_string={same_string}']
                elif kind in MEMBER_REPICK_EVENTS:
                    arpeggiated = bool(rng.random() < .5)
                    if kind == 'dyad_member_repick':
                        interval = weighted_key(rng, {name: spec[0] for name, spec in HARMONY_INTERVALS.items()})
                        roots = intervals[interval]
                        gaps = ([float(rng.uniform(*RINGING_GAP_S)) for _ in range(2)] if arpeggiated
                                else [float(rng.uniform(*RINGING_GAP_S))] * 2)
                        min_dur = max(gaps) + .4
                        root = pick_one(rng, sorted(roots))
                        options = [positions for positions in roots[root]
                                   if all(any(p['limit'] - p['onset'] > min_dur for p in by_position[pos])
                                          for pos in positions)]
                        if not options:
                            continue
                        positions = pick_one(rng, options)
                        notes = [pick_one(rng, [p for p in by_position[pos] if p['limit'] - p['onset'] > min_dur])
                                 for pos in positions]
                        metadata = [f'{kind}/interval={interval}', f'{kind}/arpeggiated={arpeggiated}']
                    else:
                        max_gap = float(rng.uniform(*RINGING_GAP_S))
                        drawn = draw_harmony_chord(rng, families, by_position, max_gap + .4)
                        if drawn is None:
                            continue
                        notes, family, _ = drawn
                        gaps = [float(rng.uniform(RINGING_GAP_S[0], max_gap)) if arpeggiated else max_gap
                                for _ in notes]
                        metadata = [f'{kind}/family={family}', f'{kind}/arpeggiated={arpeggiated}']
                    repick_idx = int(rng.integers(len(notes)))
                    repick_src = notes[repick_idx]
                    new = pick_one(rng, by_position[(repick_src['string'], repick_src['fret'])])
                    end = len(audio) / RATE
                    if arpeggiated:
                        for idx, (note, gap) in enumerate(zip(notes, gaps)):
                            add_note(audio, note, EVENT_AT_S - gap, EVENT_AT_S if idx == repick_idx else end,
                                     shift(), gain())
                    else:
                        kept = [note for idx, note in enumerate(notes) if idx != repick_idx]
                        add_strum(rng, audio, kept, EVENT_AT_S - gaps[0], end, shift, gain, np.zeros(12, np.float32))
                        add_note(audio, repick_src, EVENT_AT_S - gaps[0], EVENT_AT_S, shift(), gain())
                    add_note(audio, new, EVENT_AT_S, end, shift(), gain())
                    target[new['label']] = 1
                elif kind in MUTED_EVENTS:
                    muted = pick_one(rng, muted_pool)
                    end = len(audio) / RATE
                    ringing_under = 'none'
                    if kind == 'muted_over_ringing':
                        gap = float(rng.uniform(*RINGING_GAP_S))
                        if rng.random() < .5:
                            options = [p for p in classes[int(rng.integers(12))] if p['limit'] - p['onset'] > gap + .4]
                            if not options:
                                continue
                            add_note(audio, pick_one(rng, options), EVENT_AT_S - gap, end, shift(), gain())
                            ringing_under = 'note'
                        else:
                            drawn = draw_harmony_chord(rng, families, by_position, gap + .4)
                            if drawn is None:
                                continue
                            add_strum(rng, audio, drawn[0], EVENT_AT_S - gap, end, shift, gain,
                                      np.zeros(12, np.float32))
                            ringing_under = 'chord'
                    add_note(audio, muted, EVENT_AT_S, end, shift(), gain())
                    metadata = [f'{kind}/ringing={ringing_under}']
                elif kind in FULL_STRUM_EVENTS:
                    end = len(audio) / RATE
                    restrum = kind == 'full_restrum'
                    gap = float(rng.uniform(*FULL_STRUM_GAP_S))
                    drawn = draw_full_voicing(rng, families, by_position, gap + .4 if restrum else 0.)
                    if drawn is None:
                        continue
                    notes, details = drawn
                    partial = bool(rng.random() < FULL_PARTIAL_SHARE)
                    struck = adjacent_strings(rng, notes) if partial else notes
                    change = False
                    if restrum:
                        change = bool(rng.random() < FULL_CHANGE_SHARE)
                        if change:
                            earlier = draw_full_voicing(rng, families, by_position, gap + .4)
                            if earlier is None:
                                continue
                            add_strum(rng, audio, earlier[0], EVENT_AT_S - gap, EVENT_AT_S, shift, gain,
                                      np.zeros(12, np.float32))
                        else:
                            hit = {note['string'] for note in struck}
                            ringing_on = [note for note in notes if note['string'] not in hit]
                            if ringing_on:
                                add_strum(rng, audio, ringing_on, EVENT_AT_S - gap, end, shift, gain,
                                          np.zeros(12, np.float32))
                            add_strum(rng, audio, [note for note in notes if note['string'] in hit],
                                      EVENT_AT_S - gap, EVENT_AT_S, shift, gain, np.zeros(12, np.float32))
                            struck = [pick_one(rng, by_position[(note['string'], note['fret'])]) for note in struck]
                    add_strum(rng, audio, struck, EVENT_AT_S, end, shift, gain, target)
                    metadata = [f'{kind}/{detail}' for detail in details] + [f'{kind}/partial={partial}',
                                                                             f'{kind}/change={change}']
                elif kind in LEGATO_EVENTS:
                    end = len(audio) / RATE
                    gap = float(rng.uniform(.2, 1.2))
                    drawn = draw_harmony_chord(rng, families, by_position, gap + .4)
                    if drawn is None:
                        continue
                    notes = drawn[0]
                    old = pick_one(rng, notes)
                    steps = [step for step in (-3, -2, -1, 1, 2, 3)
                             if any(p['limit'] - p['onset'] > .5 for p in by_position.get((old['string'], old['fret'] + step), ()))]
                    if not steps:
                        continue
                    step = pick_one(rng, steps)
                    new = pick_one(rng, [p for p in by_position[(old['string'], old['fret'] + step)]
                                         if p['limit'] - p['onset'] > .5])
                    alone = bool(rng.random() < .3)
                    kept = [] if alone else [note for note in notes if note is not old]
                    if kept:
                        add_strum(rng, audio, kept, EVENT_AT_S - gap, end, shift, gain, np.zeros(12, np.float32))
                    add_note(audio, old, EVENT_AT_S - gap, EVENT_AT_S, shift(), gain())
                    # Start after the recorded pick attack so the new note enters without one.
                    add_note(audio, {**new, 'onset': new['onset'] + LEGATO_SKIP_S}, EVENT_AT_S, end, shift(),
                             gain() - float(rng.uniform(*LEGATO_QUIETER_DB)))
                    target[new['label']] = 1
                    metadata = [f'{kind}/direction={"hammer_on" if step > 0 else "pull_off"}', f'{kind}/alone={alone}']
                else:
                    gap = float(rng.uniform(.25, 2.))
                    duration = 0. if kind == 'chord' else gap + .4
                    drawn = draw_harmony_chord(rng, families, by_position, duration)
                    if drawn is None:
                        continue
                    notes, family, root = drawn
                    metadata = [f'{kind}/family={family}', f'{kind}/root={NOTE_NAMES[root]}']
                    end = len(audio) / RATE
                    if kind == 'chord':
                        add_strum(rng, audio, notes, EVENT_AT_S, end, shift, gain, target)
                    elif kind == 'chord_restrum':
                        add_strum(rng, audio, notes, EVENT_AT_S - gap, EVENT_AT_S, shift, gain,
                                  np.zeros(12, np.float32))
                        again = [pick_one(rng, by_position[(pick['string'], pick['fret'])]) for pick in notes]
                        add_strum(rng, audio, again, EVENT_AT_S, end, shift, gain, target)
                    elif kind == 'no_pick':
                        add_strum(rng, audio, notes, EVENT_AT_S - gap, end, shift, gain,
                                  np.zeros(12, np.float32))
                    else:
                        new = pick_one(rng, classes[int(rng.integers(12))])
                        kept = [pick for pick in notes if pick['string'] != new['string']]
                        add_strum(rng, audio, kept, EVENT_AT_S - gap, end, shift, gain,
                                  np.zeros(12, np.float32))
                        for stopped in (pick for pick in notes if pick['string'] == new['string']):
                            add_note(audio, stopped, EVENT_AT_S - gap, EVENT_AT_S, shift(), gain())
                        add_note(audio, new, EVENT_AT_S, end, shift(), gain())
                        target[new['label']] = 1
                if frozenset(np.flatnonzero(target == 1).tolist()) not in excluded_sets:
                    break
            else:
                raise RuntimeError(f'Could not generate an eligible common-harmony {kind} event')
            stats.update(metadata)
            stats[f'{kind}/retries'] += attempt
            stats[f'{kind}/scored_classes={int((target == 1).sum())}'] += 1
            level = float(rng.uniform(*TRAIN_NOISE_DB)) if isinstance(TRAIN_NOISE_DB, tuple) else TRAIN_NOISE_DB
            audio += noise_bed(rng, noise, len(audio), level)
            if ringing_sink is not None:
                jitters = [float(rng.uniform(*JITTER_S)) for _ in range(windows_per_event)]
                if kind in getattr(ringing_sink, 'kinds', RINGING_EVENTS):
                    ringing_sink(kind, audio, target, voices, level, jitters)
                continue
            bands = band_features(audio[round((EVENT_AT_S - .3) * RATE):], FEATURES)
            for _ in range(windows_per_event):
                windows.append(event_window(bands, .3, float(rng.uniform(*JITTER_S)), POST_MS, pre_ms=PRE_MS))
                targets.append(target)
                kinds.append(kind)
    audit = dict(sorted(stats.items()))
    if ringing_sink is not None:
        return None, None, None, audit
    return np.stack(windows), np.stack(targets), np.array(kinds), audit


def note_label(pick):
    midi = OPEN_MIDI[pick['string'] - 1] + pick['fret']
    return f'{NOTE_NAMES[midi % 12]}{midi // 12 - 1}(s{pick["string"]}f{pick["fret"]})'


def preview(args):
    """Render representative hybrid training events as WAVs (no training)."""
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Choose a new output directory: {out}')
    pool, test, _ = split()
    train_sets, test_sets = chord_set_partition(pool + test)
    index, by_position = build_hybrid_index(pool, test_sets)
    voicing_index, chord_positions = build_voicing_index(pool, train_sets)
    noise = load_noise('train')
    rng = np.random.default_rng(args.seed)
    specs = [('unusual_3_classes', 'hybrid_unusual', lambda v: len(v['classes']) == 3 and not v['stretch']),
             ('unusual_4_classes', 'hybrid_unusual', lambda v: len(v['classes']) == 4 and not v['stretch']),
             ('unusual_stretched_reach', 'hybrid_unusual', lambda v: v['stretch']),
             ('random_octave_doubled', 'hybrid_random', lambda v: len(v['classes']) < len(v['positions'])),
             ('random_wide_spread', 'hybrid_random', lambda v: v['span'] >= 25),
             ('random_close_low', 'hybrid_random', lambda v: v['register'] == 'low' and v['span'] <= 12),
             ('common_triad', 'hybrid_common', lambda v: len(v['classes']) == 3),
             ('common_four_class', 'hybrid_common', lambda v: len(v['classes']) == 4),
             ('interaction_chord_then_note', 'chord_then_note', None),
             ('interaction_chord_restrum', 'chord_restrum', None)]
    out.mkdir(parents=True)
    rows, playlist, gap = [], [], np.zeros(round(.6 * RATE), np.float32)
    for number, (name, kind, wanted) in enumerate(specs, 1):
        info, voicing = None, None
        for _ in range(5000):
            if kind in HYBRID_MIX:
                audio, target, voicing, info, _ = build_hybrid_event(rng, index, by_position, kind, [0, 1, 2],
                                                                     test_sets, tail=2.)
                if wanted(voicing):
                    break
            else:
                audio, target = build_chord_event(rng, pool, chord_positions, voicing_index, train_sets, kind,
                                                  [0, 1, 2], tail=2.)
                if frozenset(np.flatnonzero(target == 1).tolist()) not in test_sets:
                    break
        start = max(0, int(np.argmax(np.abs(audio) > 1e-4)) - round(.15 * RATE))
        level = float(rng.uniform(*TRAIN_NOISE_DB)) if isinstance(TRAIN_NOISE_DB, tuple) else TRAIN_NOISE_DB
        audio = audio + noise_bed(rng, noise, len(audio), level)
        clip = audio[start:]
        clip = (clip * (.89 / max(float(np.abs(clip).max()), 1e-9))).astype(np.float32)
        path = out / f'{number:02d}_{name}.wav'
        sf.write(path, clip, RATE, subtype='PCM_24')
        playlist += [clip, gap]
        scored = [NOTE_NAMES[i] for i in np.flatnonzero(target == 1)]
        ignored = [NOTE_NAMES[i] for i in np.flatnonzero(target == -1)]
        rows.append({'file': str(path.resolve()), 'kind': kind,
                     'scored_attack_s': round(EVENT_AT_S - start / RATE, 3),
                     'notes': ' '.join(note_label(p) for p in info['order']) if info else '',
                     'relative_db': ' '.join(f'{d:.1f}' for d in info['relative_db']) if info else '',
                     'style': f'{info["style"]} {info["spread_ms"]:.0f} ms' if info else '',
                     'semitone_span': voicing['span'] if voicing else '', 'register': voicing['register'] if voicing else '',
                     'fret_reach': voicing['reach'] if voicing else '',
                     'common_family': bool(voicing['classes'] in COMMON_FAMILY_SETS) if voicing else '',
                     'scored_classes': ' '.join(scored), 'ignored_quiet_classes': ' '.join(ignored)})
    sf.write(out / 'all_previews.wav', np.concatenate(playlist), RATE, subtype='PCM_24')
    with open(out / 'previews.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Audit the voicing distribution at training scale (draws only, no audio).
    audit_rng, audit = np.random.default_rng(args.seed + 1), Counter()
    for kind, count in HYBRID_MIX.items():
        for _ in range(count):
            v = draw_hybrid_voicing(audit_rng, index, kind)
            audit.update([f'{kind}/classes={len(v["classes"])}', f'{kind}/notes={len(v["positions"])}',
                          f'{kind}/register={v["register"]}', f'{kind}/span={v["spread"]}',
                          f'{kind}/stretch={v["stretch"]}', f'{kind}/doubled={len(v["classes"]) < len(v["positions"])}'])
    for kind in ('hybrid_unusual', 'hybrid_common'):
        audit[f'{kind}/distinct_sets'] = sum(len(sets) for sets in index[kind].values())
    audit['heldout_overlap_full_sets'] = sum(v['classes'] in test_sets for size in index['random'].values()
                                             for options in size.values() for v in options)
    (out / 'audit.json').write_text(json.dumps(dict(sorted(audit.items())), indent=2))
    for row in rows:
        print(json.dumps(row))
    print('AUDIT', json.dumps(dict(sorted(audit.items()))))
    print('Saved', out.resolve())


def build_random_test(full_coverage=False):
    target_path = FULL_COVERAGE_RANDOM_TEST if full_coverage else RANDOM_TEST
    if target_path.exists():
        raise ValueError(f'Refusing to overwrite {target_path}')
    _, held, positions = split(full_coverage=full_coverage)
    index, _ = build_random_voicing_index(held)
    missing = [size for size, count in RANDOM_TEST_MIX.items() if count and not index.get(size)]
    if missing:
        raise RuntimeError(f'No held-out playable voicings for: {missing}')
    x, labels, kinds, physical, classes, spans = make_random_set(
        np.random.default_rng(RANDOM_TEST_SEED), held, RANDOM_TEST_MIX, 1., 1, [0],
        load_noise('reference'), TEST_NOISE_DB, jitter=False)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target_path, windows=x, labels=labels, kinds=kinds,
                        physical_counts=physical, distinct_class_counts=classes, spans=spans)
    (target_path.parent / 'manifest.json').write_text(json.dumps({
        'split_mode': 'full_coverage' if full_coverage else 'legacy_position_holdout',
        'events': dict(Counter(kinds)), 'seed': RANDOM_TEST_SEED, 'held_out_positions': positions,
        'features': FEATURES, 'post_ms': POST_MS,
        'playable_voicings_by_note_count': {str(size): len(index.get(size, [])) for size in RANDOM_TEST_MIX},
        'pitch_span_semitones': {'min': int(spans.min()), 'median': float(np.median(spans)), 'max': int(spans.max())},
        'voicings': 'Uniform over playable physical-note combinations: distinct strings, fretted notes within a '
                    f'{MAX_FRET_SPAN}-fret span, open strings allowed; octave doubling allowed.',
        'labels': 'Pitch-class multilabel targets; physical note count and distinct pitch-class count stored separately.',
        'limitation': 'Source-clip disjoint for unique-MIDI positions (G#2, C#5, D#5); full-position holdout for the '
                      'other 9 classes.' if full_coverage else
                      'Fretboard positions are held out, but their pitch classes occur in training at other positions. '
                      'Held-out positions are on strings 1, 3, 4 and 6 only.'}, indent=2))
    print('Saved', target_path.resolve(), dict(Counter(kinds)))


def build_chord_test():
    if CHORD_TEST.exists():
        raise ValueError(f'Refusing to overwrite {CHORD_TEST}')
    pool, held, positions = split()
    full_pool = pool + held
    all_voicings, _ = build_voicing_index(full_pool)
    train_sets, test_sets = partition_chord_sets(all_voicings)
    assert not train_sets & test_sets
    events.CLASS_BALANCED = True
    x, labels, kinds = make_chord_set(np.random.default_rng(CHORD_TEST_SEED), full_pool, CHORD_TEST_MIX,
                                      1., 1, [0], load_noise('reference'), test_sets, TEST_NOISE_DB, jitter=False)
    CHORD_TEST.parent.mkdir(parents=True)
    np.savez_compressed(CHORD_TEST, windows=x, labels=labels, kinds=kinds)
    (CHORD_TEST.parent / 'manifest.json').write_text(json.dumps({
        'events': dict(Counter(kinds)), 'seed': CHORD_TEST_SEED, 'chord_set_split_seed': CHORD_SET_SEED,
        'chord_set_test_fraction': CHORD_SET_TEST_SHARE, 'held_out_positions_for_other_test': positions,
        'feasible_class_sets': {str(size): sum(len(s) == size for s in all_voicings) for size in (3, 4)},
        'held_out_unusual_class_sets': {str(size): sorted([sorted(s) for s in test_sets if len(s) == size])
                                        for size in (3, 4)},
        'train_test_class_set_overlap': len(train_sets & test_sets),
        'features': FEATURES, 'post_ms': POST_MS,
        'stored': 'event windows (band features), not audio',
        'synthesis': 'Exact 3/4-pitch-class voicings on distinct strings within the fret span; test combinations are '
                     'non-template sets excluded from chord training; '
                     'pinch 0-2 ms or strum 10-60 ms; ringing chords 0.25-2 s before the event',
        'noise': f'steady hiss, reference half of the noise spectrum, {TEST_NOISE_DB} dBFS',
        'labels': '1 newly attacked pitch class, 0 absent or only ringing, -1 tone >12 dB quieter (not scored)',
        'limitation': 'Tests unseen pitch-class combinations using source positions also used as isolated notes; '
                  'this isolates compositional generalization, not unseen-note or real-guitar generalization.'}, indent=2))
    print('Saved', CHORD_TEST.resolve(), dict(Counter(kinds)))


def score_chords(probability, threshold, labels, kinds):
    predicted = probability >= threshold
    truth, known = labels > .5, labels >= 0
    exact = np.all((predicted == truth) | ~known, axis=1)
    return {'exact': float(exact.mean()),
            'exact_by_kind': {kind: float(exact[kinds == kind].mean()) for kind in sorted(set(kinds))},
            'missing_notes': int((~predicted & truth).sum()), 'extra_notes': int((predicted & ~truth & known).sum()),
            'true_notes': int(truth.sum()),
            'mean_predicted_notes_on_chords': float(predicted[np.isin(kinds, ('chord3', 'chord4'))].sum(1).mean())}


def score_random_test(probability, threshold, labels, physical_counts, class_counts, spans):
    predicted = probability >= threshold
    truth, known = labels > .5, labels >= 0
    exact = np.all((predicted == truth) | ~known, axis=1)
    return {'exact': float(exact.mean()),
            'exact_by_physical_note_count': {str(count): float(exact[physical_counts == count].mean())
                                             for count in sorted(set(physical_counts))},
            'exact_by_distinct_class_count': {str(count): float(exact[class_counts == count].mean())
                                              for count in sorted(set(class_counts))},
            'exact_by_pitch_span': {f'{low}-{high}': float(exact[(spans >= low) & (spans <= high)].mean())
                                    for low, high in SPAN_BINS if np.any((spans >= low) & (spans <= high))},
            'missing_notes': int((~predicted & truth).sum()),
            'extra_notes': int((predicted & ~truth & known).sum()),
            'true_pitch_classes': int(truth.sum())}


def error_diagnostics(probability, threshold, labels):
    predicted, truth, known = probability >= threshold, labels > .5, labels >= 0
    missing, extra = (~predicted & truth), (predicted & ~truth & known)
    missed_weight, false_weight = events.chord_error_weights(labels)
    cost = np.sum(missing * missed_weight + extra * false_weight, axis=1)
    true_positive = int((predicted & truth).sum())
    return {'missing_notes': int(missing.sum()), 'false_notes': int(extra.sum()),
            'precision': true_positive / max(true_positive + int(extra.sum()), 1),
            'recall': true_positive / max(int(truth.sum()), 1),
            'attacks_with_no_reported_notes': int(((truth.sum(1) > 0) & (predicted.sum(1) == 0)).sum()),
            'mean_weighted_error': float(cost.mean()),
            'by_attacked_class_count': {
                str(count): {'events': int((np.count_nonzero(labels, axis=1) == count).sum()),
                             'missing_notes': int(missing[np.count_nonzero(labels, axis=1) == count].sum()),
                             'false_notes': int(extra[np.count_nonzero(labels, axis=1) == count].sum())}
                for count in sorted(set(np.count_nonzero(labels, axis=1).tolist()))}}


def split_training_clips(pool, rng):
    clips = sorted({pick['id'].rsplit('#', 1)[0] for pick in pool})
    validation = {clip for clip in clips if rng.random() < .2}
    return ([pick for pick in pool if pick['id'].rsplit('#', 1)[0] not in validation],
            [pick for pick in pool if pick['id'].rsplit('#', 1)[0] in validation])


def run(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Choose a new output directory: {out}')
    pool, test, positions = split(full_coverage=args.full_coverage_split)
    assert not {p['id'].rsplit('#', 1)[0] for p in pool} & {p['id'].rsplit('#', 1)[0] for p in test}
    assert not {p['id'] for p in pool} & ({p['id'] for p in test} | five_note_reference()[3])
    five_rows, five_audio, five_truth, _ = five_note_reference()
    train_chord_sets, test_chord_sets = chord_set_partition(pool + test)
    assert not train_chord_sets & test_chord_sets
    events.CLASS_BALANCED = True
    rng = np.random.default_rng(args.seed)
    train_pool, val_pool = split_training_clips(pool, rng)
    if args.full_coverage_split:
        missing_midis = ({OPEN_MIDI[p['string'] - 1] + p['fret'] for p in pool}
                         - {OPEN_MIDI[p['string'] - 1] + p['fret'] for p in train_pool})
        assert not missing_midis, f'Training split missing MIDI pitches: {sorted(missing_midis)}'
    noise = load_noise('train')
    harmony_stats = None
    if args.common_harmony:
        out.mkdir(parents=True)
        harmony_stats = {}
        datasets = []
        member_repick = args.member_repick_scale if args.member_repick_scenes else 0.
        muted_pools = load_muted_picks() if args.muted_scenes else (None, None)
        muted_events = ({'muted_pick': MUTED_EVENTS['muted_pick']} if args.muted_alone_only else MUTED_EVENTS) \
            if args.muted_scenes else False
        if muted_events:
            muted_events = {kind: weight * args.muted_scale for kind, weight in muted_events.items()}
        extra_events = {kind: weight * args.full_strum_scale for kind, weight in FULL_STRUM_EVENTS.items()} \
            if args.full_strum_scale else {}
        if args.legato_scenes:
            extra_events.update(LEGATO_EVENTS)
        for (name, offset, total, copies, shifts), source, muted_pool in zip(
                HARMONY_SPLITS, (train_pool, val_pool), muted_pools, strict=True):
            dataset = make_harmony_set(np.random.default_rng(args.seed + offset), source, total, copies, shifts, noise,
                                       test_chord_sets, detune=args.legacy_harmony_detune,
                                       ringing=args.ringing_scenes, member_repick=member_repick, muted_pool=muted_pool,
                                       muted_events=muted_events or None, extra_events=extra_events)
            datasets.append(dataset[:3])
            harmony_stats[name] = {'event_counts': harmony_counts(total, args.ringing_scenes, member_repick,
                                                                  muted_events, extra_events),
                                   'statistics': dataset[3]}
            if muted_pool is not None:
                harmony_stats[name]['muted_source_picks'] = len(muted_pool)
            print('HARMONY_DATA', name, json.dumps(harmony_stats[name]), flush=True)
            del dataset
        train_set, val_set = datasets
        del datasets
        (out / 'data_audit.json').write_text(json.dumps(harmony_stats, indent=2))
    else:
        train_set = make_set(rng, train_pool, args.scale, 4, [0, 1, 2], noise, 'realistic', FEATURES, POST_MS, True, 'all')
        val_set = make_set(np.random.default_rng(args.seed + 1), val_pool, .5, 2, [0], noise, 'realistic', FEATURES, POST_MS,
                           True, 'all')
    base_counts = {'train': dict(Counter(train_set[2])), 'validation': dict(Counter(val_set[2]))}
    chord_mix = CHORD_INTERACTION_MIX if args.random_scale else CHORD_MIX
    if args.chord_scale:
        # Separate random streams: the 1/2-note examples above are identical to the previous run.
        chord_train = make_chord_set(np.random.default_rng(args.seed + 100), train_pool, chord_mix, args.chord_scale, 4,
                         [0, 1, 2], noise, train_chord_sets)
        chord_val = make_chord_set(np.random.default_rng(args.seed + 101), val_pool, chord_mix, args.chord_scale / 8, 2,
                       [0], noise, train_chord_sets)
        train_set = tuple(np.concatenate(parts) for parts in zip(train_set, chord_train))
        val_set = tuple(np.concatenate(parts) for parts in zip(val_set, chord_val))
        del chord_train, chord_val
    random_counts = {'train': {}, 'validation': {}}
    if args.random_scale:
        # Skip the chord test's reserved pitch-class sets so that test stays unseen.
        random_train = make_random_set(np.random.default_rng(args.seed + 200), train_pool, RANDOM_MIX,
                                       args.random_scale, 4, [0, 1, 2], noise, excluded_sets=test_chord_sets)
        random_val = make_random_set(np.random.default_rng(args.seed + 201), val_pool, RANDOM_MIX,
                                     args.random_scale / 8, 2, [0], noise, excluded_sets=test_chord_sets)
        train_set = tuple(np.concatenate((base, extra)) for base, extra in zip(
            train_set, (random_train[0], random_train[1], random_train[2])))
        val_set = tuple(np.concatenate((base, extra)) for base, extra in zip(
            val_set, (random_val[0], random_val[1], random_val[2])))
        random_counts = {'train': dict(Counter(random_train[2])),
                         'validation': dict(Counter(random_val[2]))}
        del random_train, random_val
    hybrid_stats = None
    if args.hybrid_scale:
        hybrid_train = make_hybrid_set(np.random.default_rng(args.seed + 300), train_pool, args.hybrid_scale, 4,
                                       [0, 1, 2], noise, train_chord_sets, test_chord_sets)
        hybrid_val = make_hybrid_set(np.random.default_rng(args.seed + 301), val_pool, args.hybrid_scale / 8, 2,
                                     [0], noise, train_chord_sets, test_chord_sets)
        train_set = tuple(np.concatenate(parts) for parts in zip(train_set, hybrid_train[:3]))
        val_set = tuple(np.concatenate(parts) for parts in zip(val_set, hybrid_val[:3]))
        hybrid_stats = {'train_events': hybrid_train[3], 'validation_events': hybrid_val[3]}
        del hybrid_train, hybrid_val
    pick_counts = {'train_picks_by_class': dict(sorted(Counter(NOTE_NAMES[p['label']] for p in pool).items())),
                   'train_picks_by_source': dict(Counter(p['source'] for p in pool))}
    # The pick audio is only needed to build examples; release it before training.
    del pool, test, train_pool, val_pool, noise
    gc.collect()
    test_path = FULL_COVERAGE_TEST if args.full_coverage_split else TEST
    random_path = FULL_COVERAGE_RANDOM_TEST if args.full_coverage_split else RANDOM_TEST
    data = np.load(test_path)
    test_input = to_input(np.stack([event_window(band_features(clip, FEATURES), .3, post_ms=POST_MS, pre_ms=PRE_MS)
                                    for clip in data['audio']]), delta_channel=args.delta_channel)
    chord_data = np.load(CHORD_TEST)
    chord_input = to_input(chord_data['windows'], delta_channel=args.delta_channel)
    random_data = np.load(random_path) if args.random_scale or args.hybrid_scale or args.common_harmony else None
    random_input = to_input(random_data['windows'], delta_channel=args.delta_channel) if random_data is not None else None
    track_rows, track_audio, track_truth = reference_track()
    out.mkdir(parents=True, exist_ok=True)
    report = {'output_mode': 'all', 'output_notes': NOTE_NAMES, 'features': FEATURES, 'post_ms': POST_MS, 'pre_ms': PRE_MS,
              'chords': 'realistic', 'focused_mix': True, 'class_balanced_draws': True, 'scale': args.scale,
              'chord_scale': args.chord_scale, 'chord_mix': chord_mix if args.chord_scale else None,
              'random_scale': args.random_scale,
              'random_event_mix': {f'{size}_notes': count for size, count in RANDOM_MIX.items()}
                                  if args.random_scale else None,
              'common_chord_share': COMMON_CHORD_SHARE,
              'chord_set_split_seed': CHORD_SET_SEED,
              'train_chord_class_sets': {str(size): sum(len(s) == size for s in train_chord_sets)
                                         for size in (3, 4)},
              'heldout_unusual_chord_class_sets': {str(size): sorted([sorted(s) for s in test_chord_sets
                                                                        if len(s) == size])
                                                   for size in (3, 4)},
              'base_event_windows': base_counts,
              'random_event_windows': random_counts,
              'hybrid_scale': args.hybrid_scale,
              'common_harmony': {'event_weights': HARMONY_EVENTS, 'family_weights_and_templates': HARMONY_FAMILIES,
                                 'interval_weights_and_steps': HARMONY_INTERVALS, 'audit': harmony_stats,
                                 'legacy_per_note_detuning': args.legacy_harmony_detune,
                                 'ringing_scenes': {'percent_added': RINGING_EVENTS, 'gap_s': RINGING_GAP_S}
                                                   if args.ringing_scenes else None,
                                 'member_repick_scenes': {'percent_added': {k: v * args.member_repick_scale
                                                                            for k, v in MEMBER_REPICK_EVENTS.items()},
                                                          'scale': args.member_repick_scale, 'gap_s': RINGING_GAP_S}
                                                         if args.member_repick_scenes else None,
                                 'muted_scenes': {'percent_added': muted_events if args.common_harmony else None,
                                                  'labels': str(MUTED_LABELS),
                                                  'validation_from_s': MUTED_VALIDATION_FROM_S,
                                                  'target': 'all pitch classes 0'}
                                                 if args.muted_scenes else None,
                                 'extra_scenes_percent_added': extra_events or None,
                                 'lr_decay': args.lr_decay,
                                 'extension_policy': 'Root/guide-tone reductions: 9, m9, maj9, 11, 13; 7sus4.',
                                 'root_policy': 'Uniform among available roots after held-out-set exclusion.'}
                                if args.common_harmony else None,
              'hybrid': {'mix': HYBRID_MIX, 'interactions': CHORD_INTERACTION_MIX,
                         'stretch_share': HYBRID_STRETCH_SHARE, 'max_reach': HYBRID_MAX_REACH,
                         'common_families': COMMON_FAMILIES, 'stats': hybrid_stats} if args.hybrid_scale else None,
              'all_event_windows': {'train': dict(Counter(train_set[2])), 'validation': dict(Counter(val_set[2]))},
              'widths': args.widths, 'parameters': None, 'thresholds_searched': list(THRESHOLDS),
              'delta_channel': args.delta_channel, 'batch_norm': args.batch_norm,
              'freq_pools': args.freq_pools, 'kernel_freq': args.kernel_freq, 'hidden_dense': args.hidden_dense,
              'causal_mask': args.causal_mask,
              'asymmetric_chords': args.asymmetric_chords,
              'training_loss_weights': {'false_chord_note': args.chord_false_loss_weight,
                                        'false_single_and_no_attack_note': args.single_false_loss_weight,
                                        'missed_two_class_note': 1.,
                                        'missed_three_class_note': args.chord_miss_three_loss_weight,
                                        'missed_four_class_note': args.chord_miss_four_loss_weight,
                                        'single_and_no_attack_weights': 1.}
                                       if args.asymmetric_chords else None,
              'error_policy': {'false_chord_note': events.CHORD_FALSE_WEIGHT,
                               'missed_two_class_note': 1.,
                               'missed_three_class_note': events.CHORD_MISS_THREE_WEIGHT,
                               'missed_four_class_note': events.CHORD_MISS_FOUR_WEIGHT,
                               'single_and_no_attack_weights': 1.,
                               'cardinality': 'Attacked classes including quiet masked tones; masked tones remain unscored.',
                               'threshold_selection': 'Minimum validation weighted error; exact-set tie-break.'}
                              if args.asymmetric_chords else None,
              'test': str(test_path), 'chord_test': str(CHORD_TEST), 'random_test': str(random_path),
              'split_mode': 'full_coverage' if args.full_coverage_split else 'legacy_position_holdout',
              'reference_track': str(REFERENCE_TRACK),
              'held_out_positions': positions, 'five_note_reference': str(FIVE_NOTE),
              'five_note_note': 'its source clips (take p2 of A string frets 0-4) are excluded from training; '
                                'takes p0/p1 of the same positions remain',
              **pick_counts,
              'train_windows': len(train_set[1]), 'validation_windows': len(val_set[1]),
              'excluded_by_review': 'review_exclusions.csv applied in load_pool', 'seeds': {}}
    for seed in args.seeds:
        model, epochs, best = train(tf, train_set, val_set, seed, args.epochs, tuple(args.widths),
                        asymmetric_chords=args.asymmetric_chords,
                        chord_false_weight=args.chord_false_loss_weight,
                        chord_miss_three_weight=args.chord_miss_three_loss_weight,
                        chord_miss_four_weight=args.chord_miss_four_loss_weight,
                        stream_batches=args.stream_batches, lr_decay=args.lr_decay,
                        delta_channel=args.delta_channel, batch_norm=args.batch_norm,
                        freq_pools=tuple(args.freq_pools), kernel_freq=args.kernel_freq,
                        hidden_dense=args.hidden_dense,
                        single_false_weight=args.single_false_loss_weight,
                        causal_mask=args.causal_mask)
        report['parameters'] = int(model.count_params())
        model.save(out / f'float_seed{seed}.keras')
        if seed == args.seeds[0]:
            model.save(out / 'float.keras')
        val_probability = 1 / (1 + np.exp(-model(to_input(val_set[0], delta_channel=args.delta_channel),
                                                 training=False).numpy()))
        val_truth, val_known = val_set[1] > .5, val_set[1] >= 0
        threshold = max(THRESHOLDS, key=lambda t: np.mean(np.all(((val_probability >= t) == val_truth) | ~val_known, axis=1)))
        exact_threshold = threshold
        if args.asymmetric_chords:
            threshold = min(THRESHOLDS, key=lambda candidate: (
                error_diagnostics(val_probability, candidate, val_set[1])['mean_weighted_error'],
                -np.mean(np.all(((val_probability >= candidate) == val_truth) | ~val_known, axis=1))))
        test_probability = 1 / (1 + np.exp(-model(test_input, training=False).numpy()))
        chord_probability = 1 / (1 + np.exp(-model(chord_input, training=False).numpy()))
        result = {'epochs': epochs, 'best_epoch': best, 'threshold': float(threshold),
                  'exact_selected_threshold': float(exact_threshold),
                  'validation_errors': error_diagnostics(val_probability, threshold, val_set[1]),
                  'heldout_errors': error_diagnostics(test_probability, threshold, data['labels']),
                  'validation_exact': float(np.mean(np.all(((val_probability >= threshold) == val_truth) | ~val_known, axis=1))),
                  'heldout_test': score_test(test_probability, threshold, data['labels'], data['kinds']),
                'chord_test': score_chords(chord_probability, threshold,
                                             chord_data['labels'], chord_data['kinds']),
                'chord_errors': error_diagnostics(chord_probability, threshold, chord_data['labels']),
                'chord_errors_at_exact_threshold': error_diagnostics(chord_probability, exact_threshold,
                                                     chord_data['labels']),
                  'reference_track': score_five_note(model, threshold, track_rows, track_audio, track_truth),
                  'five_note_reference': score_five_note(model, threshold, five_rows, five_audio, five_truth)}
        if random_data is not None:
            random_probability = 1 / (1 + np.exp(-model(random_input, training=False).numpy()))
            result['random_errors'] = error_diagnostics(random_probability, threshold, random_data['labels'])
            result['random_test'] = score_random_test(random_probability, threshold, random_data['labels'],
                                                     random_data['physical_counts'],
                                                     random_data['distinct_class_counts'], random_data['spans'])
        report['seeds'][str(seed)] = result
        print('SEED', seed, json.dumps(result), flush=True)
        del model, val_probability, test_probability, chord_probability
        if random_data is not None:
            del random_probability
        tf.keras.backend.clear_session()
        gc.collect()
    report['mean'] = {'heldout_exact': float(np.mean([r['heldout_test']['exact'] for r in report['seeds'].values()])),
                      'heldout_exact_by_kind': {kind: float(np.mean([r['heldout_test']['exact_by_kind'][kind]
                                                                     for r in report['seeds'].values()]))
                                                for kind in TEST_MIX},
                      'chord_exact': float(np.mean([r['chord_test']['exact'] for r in report['seeds'].values()])),
                      'chord_exact_by_kind': {kind: float(np.mean([r['chord_test']['exact_by_kind'][kind]
                                                                   for r in report['seeds'].values()]))
                                              for kind in CHORD_TEST_MIX},
                      'reference_track_correct_per_seed': [r['reference_track']['correct'] for r in report['seeds'].values()],
                      'five_note_correct_per_seed': [r['five_note_reference']['correct'] for r in report['seeds'].values()]}
    if random_data is not None:
        report['mean']['random_test_exact'] = float(np.mean([r['random_test']['exact'] for r in report['seeds'].values()]))
        report['mean']['random_test_by_physical_note_count'] = {
            str(count): float(np.mean([r['random_test']['exact_by_physical_note_count'][str(count)]
                                       for r in report['seeds'].values()])) for count in range(1, 5)}
    (out / 'scores.json').write_text(json.dumps(report, indent=2))
    print('MEAN', json.dumps(report['mean']), flush=True)
    print('Saved', out.resolve(), flush=True)


def main():
    global POST_MS, PRE_MS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('test', 'chord-test', 'random-test', 'train', 'preview'))
    parser.add_argument('--out', default='artifacts/all_events_20261103')
    parser.add_argument('--scale', type=float, default=2., help='Training events relative to the ACD focused mix (3200)')
    parser.add_argument('--chord-scale', type=float, default=0., help='Share of CHORD_MIX (3/4-note events) to add')
    parser.add_argument('--random-scale', type=float, default=0., help='Scale for the randomized 1-4 physical-note event mix')
    parser.add_argument('--hybrid-scale', type=float, default=0.,
                        help='Scale for HYBRID_MIX standalone chords plus chord interactions (replaces --chord-scale)')
    parser.add_argument('--common-harmony', action='store_true',
                        help='Replace all training examples with the weighted common-harmony distribution')
    parser.add_argument('--legacy-harmony-detune', action='store_true',
                        help='Restore independent per-note detuning for common-harmony training')
    parser.add_argument('--member-repick-scale', type=float, default=1.,
                        help='Scale factor on MEMBER_REPICK_EVENTS when --member-repick-scenes is set')
    parser.add_argument('--member-repick-scenes', action='store_true',
                        help='Add re-pick of one member note while a dyad or chord is ringing')
    parser.add_argument('--muted-scenes', action='store_true',
                        help='Add confirmed muted picks (alone or over ringing notes) with no pitch target')
    parser.add_argument('--muted-alone-only', action='store_true',
                        help='With --muted-scenes, keep only muted picks alone (no ringing notes underneath)')
    parser.add_argument('--muted-scale', type=float, default=1., help='Scale factor on the muted scene share')
    parser.add_argument('--full-strum-scale', type=float, default=0.,
                        help='Add 5-6 string strums and re-strums: scale factor on FULL_STRUM_EVENTS')
    parser.add_argument('--legato-scenes', action='store_true',
                        help='Add hammer-on/pull-off style note changes over ringing strings (experimental)')
    parser.add_argument('--lr-decay', action='store_true',
                        help='Halve the learning rate after 3 and 6 epochs without validation improvement')
    parser.add_argument('--ringing-scenes', action='store_true',
                        help='Add new-note-over-ringing-note and same-note re-pick scenes to common-harmony training')
    parser.add_argument('--asymmetric-chords', action='store_true',
                        help='Penalize false chord tones more than omissions, using cardinality-aware weights')
    parser.add_argument('--chord-false-loss-weight', type=float, default=2.)
    parser.add_argument('--single-false-loss-weight', type=float, default=1.,
                        help='False-note loss weight for single-note and no-attack/muted events (default 1.0)')
    parser.add_argument('--chord-miss-three-loss-weight', type=float, default=.85)
    parser.add_argument('--chord-miss-four-loss-weight', type=float, default=.75)
    parser.add_argument('--widths', type=int, nargs=3, default=[8, 16, 24], help='Conv filters per layer')
    parser.add_argument('--delta-channel', action='store_true',
                        help='Append a second input channel of each frame minus the pre-onset mean')
    parser.add_argument('--batch-norm', action='store_true', help='Add BatchNormalization after each Conv2D')
    parser.add_argument('--freq-pools', type=int, nargs=3, default=[2, 2, 2],
                        help='Frequency MaxPool stride per conv layer')
    parser.add_argument('--kernel-freq', type=int, default=5, help='Frequency kernel width for Conv2D')
    parser.add_argument('--hidden-dense', type=int, default=0,
                        help='If >0, pool time and add a hidden Dense layer before the output')
    parser.add_argument('--post-ms', type=int, default=POST_MS,
                        help='Post-onset audio window length in milliseconds (default 192)')
    parser.add_argument('--pre-ms', type=int, default=PRE_MS,
                        help='Pre-onset audio window length in milliseconds (default 96)')
    parser.add_argument('--sus-weight', type=float, default=5.,
                        help='Relative harmony-family weight for sus2/sus4 chords (default 5)')
    parser.add_argument('--causal-mask', action='store_true',
                        help='Train an anytime model by randomly masking future frames at 48/84/120/156/192 ms')
    parser.add_argument('--stream-batches', action='store_true', help='Convert training inputs to tensors one batch at a time')
    parser.add_argument('--full-coverage-split', action='store_true',
                        help='Hold out only take p2 for unique-MIDI positions so all 36 absolute pitches appear in training')
    parser.add_argument('--seed', type=int, default=20261029)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    if args.common_harmony and (args.chord_scale or args.random_scale or args.hybrid_scale):
        parser.error('--common-harmony replaces all add-on dataset modes')
    if args.legacy_harmony_detune and not (args.command == 'train' and args.common_harmony):
        parser.error('--legacy-harmony-detune requires train --common-harmony')
    if args.muted_scenes and not (args.command == 'train' and args.common_harmony) or (
            args.muted_scenes and args.legacy_harmony_detune):
        parser.error('--muted-scenes requires train --common-harmony without --legacy-harmony-detune')
    if args.muted_alone_only and not args.muted_scenes:
        parser.error('--muted-alone-only requires --muted-scenes')
    if (args.full_strum_scale or args.legato_scenes) and not (args.command == 'train' and args.common_harmony):
        parser.error('--full-strum-scale and --legato-scenes require train --common-harmony')
    if args.member_repick_scenes and not (args.command == 'train' and args.common_harmony):
        parser.error('--member-repick-scenes requires train --common-harmony')
    if args.ringing_scenes and not (args.command == 'train' and args.common_harmony):
        parser.error('--ringing-scenes requires train --common-harmony')
    if min(args.chord_false_loss_weight, args.single_false_loss_weight,
           args.chord_miss_three_loss_weight, args.chord_miss_four_loss_weight) <= 0.:
        parser.error('Chord loss weights must be positive')
    if args.hybrid_scale and (args.chord_scale or args.random_scale):
        parser.error('--hybrid-scale replaces --chord-scale and --random-scale')
    POST_MS = args.post_ms
    PRE_MS = args.pre_ms
    HARMONY_FAMILIES['sus'] = (args.sus_weight, HARMONY_FAMILIES['sus'][1])
    {'test': lambda: build_test(args.full_coverage_split), 'chord-test': build_chord_test,
     'random-test': lambda: build_random_test(args.full_coverage_split),
     'preview': lambda: preview(args)}.get(args.command, lambda: run(args))()


if __name__ == '__main__':
    main()
