#!/usr/bin/env python3
"""Event-gated A/C/D detection: at each pick, report only the newly picked pitch classes, not ringing ones."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf

from compare_clean_data import read_audio
from event_midi_prototype import RATE, HOP, detect_onsets
from scipy.signal import resample_poly
from train_acd_chords import MAX_FRET_SPAN, load_pool
from train_three_notes import CLASS_NAMES, SHIFTS, augment, band_db, normalize

REFERENCE = Path('captures/acd_event_reference_heldout_notes_20261029')
ACD_NOTES = Path('recordings/acd_notes_v2_20261029/notes.csv')
ACD_V2_NOTES = Path('recordings/acd_v2_notes_20261030/notes.csv')
REVIEW_EXCLUSIONS = Path('recordings/realchords/pickup_long_notes/review_exclusions.csv')
HELD_OUT_FRACTION = .3
# The tiny guitar: A, C and D in two octaves each (A2 A3 C3 C4 D3 D4).
SCOPE_MIDI = {45, 57, 48, 60, 50, 62}
NOISE = Path('recordings/realchords/pickup/noise.mp3')
REFERENCE_NOISE_DB = -80.
TRAIN_NOISE_DB = (-90., -70.)
MERGE_S = .08
THRESHOLDS = tuple(np.round(np.arange(.3, .81, .05), 2))
OPEN_MIDI = (40, 45, 50, 55, 59, 64)
NOTE_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
ABSOLUTE_MIDI = tuple(sorted(SCOPE_MIDI))
ABSOLUTE_NAMES = tuple(f'{NOTE_NAMES[n % 12]}{n // 12 - 1}' for n in ABSOLUTE_MIDI)
CONTEXT_S = .096
WINDOW_FRAMES = 48
JITTER_S = (-.02, .03)
EVENT_AT_S = 2.4
DETECTOR_THRESHOLD = 8.
MATCH_S = .05
MIX = {'single': 600, 'dyad': 600, 'staggered': 1200, 'staggered_same_class': 300, 'no_pick': 500}
# Realistic chords (player-reviewed 2026-10-30): pinches and strums in string order, wide balance.
CHORD_BALANCE_DB = 18.
DONT_CARE_BELOW_DB = 12.
PINCH_SHARE = .25
STRUM_FIRST_LOUDER = .75
# Analysis windows (samples, band range Hz); same 96 log bands as band_db, longer windows for low bands.
FEATURES = {'multires': ((2048, 0., 300.), (1024, 300., 1000.), (512, 1000., 1e9)),
            'low1024': ((1024, 0., 1000.), (512, 1000., 1e9))}
BAND_HZ = np.geomspace(55, 7000, 96)
PINCH_GAP_S, STRUM_GAP_S = (0., .002), (.002, .05)
CHORD_GAIN_DB = (-24., 12.)
ACD_IN_ALL = tuple(NOTE_NAMES.index(name) for name in CLASS_NAMES)
# Set by the all-pitch-class trainer: draw a pitch class uniformly first, then a pick of it.
CLASS_BALANCED = False


def two_strings(first, second):
    fretted = [pick['fret'] for pick in (first, second) if pick['fret'] > 0]
    return first['string'] != second['string'] and (len(fretted) < 2 or abs(fretted[0] - fretted[1]) <= MAX_FRET_SPAN)


def noise_bed(rng, spectrum, length, level_db):
    # Steady hiss with the pickup noise spectrum and random phase; the recording itself has clicks the detector fires on.
    size = 2 * (len(spectrum) - 1)
    count = -(-2 * length // size) + 2
    phases = np.exp(2j * np.pi * rng.random((count, len(spectrum))))
    blocks = np.fft.irfft(np.sqrt(spectrum) * phases, n=size, axis=1).astype(np.float32)
    window = np.hanning(size + 1)[:size].astype(np.float32)
    bed = np.zeros((count + 1) * size // 2 + size, np.float32)
    for index, block in enumerate(blocks):
        bed[index * size // 2:index * size // 2 + size] += block * window
    bed = bed[size // 2:size // 2 + length]
    return bed * (10 ** (level_db / 20) / np.sqrt(np.mean(bed ** 2)))


def load_noise(half, quiet_db=-70., min_s=.5, size=4096):
    # Average power spectrum of the quiet stretches (handling bursts up to -30 dBFS are skipped).
    noise = read_audio(NOISE)
    middle = len(noise) // 2
    noise = noise[:middle] if half == 'reference' else noise[middle:]
    block = RATE // 10
    levels = 20 * np.log10(np.sqrt(np.mean(noise[:len(noise) // block * block].reshape(-1, block) ** 2, axis=1)) + 1e-12)
    segments, start = [], None
    for index, quiet in enumerate(list(levels < quiet_db) + [False]):
        if quiet and start is None:
            start = index
        elif not quiet and start is not None:
            if index - start >= min_s * 10:
                segments.append(noise[start * block:index * block])
            start = None
    frames = np.concatenate([np.lib.stride_tricks.sliding_window_view(segment, size)[::size // 2]
                             for segment in segments if len(segment) >= size])
    return np.mean(np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2, axis=0)


def fade_edges(audio, seconds=.02):
    count = min(round(seconds * RATE), len(audio) // 2)
    audio[:count] *= np.linspace(0, 1, count, dtype=np.float32)
    audio[len(audio) - count:] *= np.linspace(1, 0, count, dtype=np.float32)
    return audio


def merge_onsets(onsets, gap_s=MERGE_S):
    merged = []
    for onset in sorted(onsets):
        if not merged or onset - merged[-1] > gap_s:
            merged.append(onset)
    return merged


def midi(pick):
    return OPEN_MIDI[pick['string'] - 1] + pick['fret']


def note_name(pick):
    return f'{NOTE_NAMES[midi(pick) % 12]}{midi(pick) // 12 - 1}'


def output_labels(output_mode):
    return {'pitch_class': CLASS_NAMES, 'absolute': ABSOLUTE_NAMES, 'all': NOTE_NAMES}[output_mode]


def output_index(pick, output_mode):
    return ABSOLUTE_MIDI.index(midi(pick)) if output_mode == 'absolute' else pick['label']


def output_names(row, output_mode):
    labels = output_labels(output_mode)
    return ' '.join(labels[i] for i in np.flatnonzero(row)) or '-'


def acd_to_all(values):
    """A/C/D columns placed into the 12 pitch-class columns (others 0)."""
    result = np.zeros(values.shape[:-1] + (len(NOTE_NAMES),), dtype=values.dtype)
    result[..., list(ACD_IN_ALL)] = values
    return result


def to_pitch_classes(values, output_mode):
    if output_mode == 'pitch_class':
        return values
    result = np.zeros(values.shape[:-1] + (len(CLASS_NAMES),), dtype=bool)
    for index, midi_value in enumerate(ABSOLUTE_MIDI):
        class_index = {9: 0, 0: 1, 2: 2}[midi_value % 12]
        result[..., class_index] |= values[..., index]
    return result


def held_out_note_ids():
    """The last 30% of the notes in each ACD recording, in playing order."""
    by_recording = {}
    for row in csv.DictReader(ACD_NOTES.open()):
        by_recording.setdefault(row['source_member'], []).append(row)
    held = set()
    for rows in by_recording.values():
        rows.sort(key=lambda row: float(row['onset_source_s']))
        held |= {row['note_id'] for row in rows[len(rows) - round(len(rows) * HELD_OUT_FRACTION):]}
    return held


def load_notes(require_s, old='none'):
    """ACD notes (test = held-out notes), plus older recordings of in-scope pitches: none, all, or at the
    ACD positions only (same) / other positions only (other)."""
    held, acd, older = held_out_note_ids(), [], []
    for pick in load_pool(require_s):
        if pick['source'] == 'acd_note':
            pick['test'] = Path(pick['id'].split('#')[0]).stem in held
            acd.append(pick)
        elif old != 'none' and midi(pick) in SCOPE_MIDI:
            pick['test'] = False
            older.append(pick)
    acd_positions = {(p['string'], p['fret']) for p in acd}
    if old == 'same':
        older = [p for p in older if (p['string'], p['fret']) in acd_positions]
    elif old == 'other':
        older = [p for p in older if (p['string'], p['fret']) not in acd_positions]
    assert all(midi(pick) in SCOPE_MIDI for pick in acd + older)
    return acd + older


def load_v2_notes(require_s):
    """Player-reviewed acd_v2 single notes (all training; the recorded two-note reference is the test)."""
    pool = []
    for row in csv.DictReader(ACD_V2_NOTES.open()):
        audio = read_audio(ACD_V2_NOTES.parent / row['file'])
        shifted = [audio if cents == 0 else resample_poly(audio, up, down).astype(np.float32) for cents, up, down in SHIFTS]
        onset, limit = float(row['onset_in_clip_s']), len(audio) / RATE - .02
        if limit - onset >= require_s:
            pool.append({'id': f'{ACD_V2_NOTES.parent / row["file"]}#0', 'audio': shifted, 'onset': onset, 'limit': limit,
                         'label': CLASS_NAMES.index(row['pitch_class']), 'string': int(row['string']),
                         'fret': int(row['fret']), 'source': 'acd_v2_note', 'test': False})
    assert all(midi(pick) in SCOPE_MIDI for pick in pool)
    return pool


def training_notes(pool_name, acd_fraction):
    """Training notes for one pool; ACD subsets are nested and stratified per recording."""
    if pool_name in ('acd_v2', 'acd_v2_old'):
        return training_notes(pool_name.replace('_v2', ''), acd_fraction) + load_v2_notes(.55)
    old = {'acd': 'none', 'acd_old': 'all', 'acd_old_same': 'same', 'acd_old_other': 'other', 'old': 'all'}[pool_name]
    notes = [pick for pick in load_notes(.55, old) if not pick['test']]
    if pool_name == 'old':
        acd_fraction = 0.
    rng = np.random.default_rng(0)
    by_recording = {}
    for pick in notes:
        if pick['source'] == 'acd_note':
            by_recording.setdefault(Path(pick['id'].split('#')[0]).stem.rsplit('_', 1)[0], []).append(pick)
    keep = set()
    for picks in by_recording.values():
        order = rng.permutation(len(picks))
        keep |= {picks[i]['id'] for i in order[:round(len(picks) * acd_fraction)]}
    older = [pick for pick in notes if pick['source'] != 'acd_note']
    if pool_name == 'acd_old_other':
        # Same pitch counts as the older picks at the ACD positions, so only the position (variety) differs.
        wanted = Counter(midi(p) for p in load_notes(.55, 'same') if p['source'] != 'acd_note')
        chosen = []
        for pitch, count in sorted(wanted.items()):
            options = [p for p in older if midi(p) == pitch]
            chosen += [options[i] for i in sorted(rng.choice(len(options), count, replace=False))]
        older = chosen
    return [pick for pick in notes if pick['id'] in keep] + older


def add_note(out, pick, at_s, until_s, shift, gain_db, pre_s=.01):
    """Mix a recorded pick into out so its onset lands at at_s; the clip enters pre_s before the pick."""
    cents, up, down = SHIFTS[shift]
    scale = up / down
    audio = pick['audio'][shift]
    onset = round(pick['onset'] * scale * RATE)
    first = max(0, onset - round(pre_s * RATE))
    last = min(round(pick['limit'] * scale * RATE), onset + round((until_s - at_s) * RATE))
    segment = audio[first:last].astype(np.float32) * 10 ** (gain_db / 20)
    fade_edges(segment, pre_s)
    start = round(at_s * RATE) - (onset - first)
    left, right = max(0, start), min(len(out), start + len(segment))
    out[left:right] += segment[left - start:right - start]


def draw(rng, items):
    if CLASS_BALANCED:
        labels = sorted({item['label'] for item in items})
        label = labels[int(rng.integers(len(labels)))]
        items = [item for item in items if item['label'] == label]
    return items[int(rng.integers(len(items)))]


def partner_table(pool):
    table = {True: {}, False: {}}
    for first in pool:
        for same in (True, False):
            table[same][first['id']] = [p for p in pool if (p['label'] == first['label']) == same and two_strings(first, p)]
    return table


def draw_pair(rng, pool, table, same, first_filter=lambda pick: True):
    first = draw(rng, [p for p in pool if table[same][p['id']] and first_filter(p)])
    return first, draw(rng, table[same][first['id']])


def window_rms(pick, shift):
    cents, up, down = SHIFTS[shift]
    onset = round(pick['onset'] * up / down * RATE)
    return float(np.sqrt(np.mean(pick['audio'][shift][onset:onset + round(CONTEXT_S * RATE)] ** 2))) + 1e-9


def add_chord(rng, audio, first, second, end, shift, gain, target, output_mode='pitch_class'):
    """Pinch (0-2 ms) or strum (2-50 ms, string order of a down or up stroke) with a controlled balance."""
    pinch = rng.random() < PINCH_SHARE
    gap = float(rng.uniform(*(PINCH_GAP_S if pinch else STRUM_GAP_S)))
    if pinch:
        swap = rng.random() < .5
    else:
        down = rng.random() < .5
        swap = (first['string'] > second['string']) == down
    earlier, later = (second, first) if swap else (first, second)
    # Player: in a strum the first struck note is usually the loudest.
    louder_first = not pinch and rng.random() < STRUM_FIRST_LOUDER
    balance = -float(rng.uniform(0, CHORD_BALANCE_DB)) if louder_first else float(rng.uniform(
        -CHORD_BALANCE_DB if pinch else 0., CHORD_BALANCE_DB))
    shifts = shift(), shift()
    gains = [gain(), 0.]
    gains[1] = float(np.clip(20 * np.log10(window_rms(earlier, shifts[0]) / window_rms(later, shifts[1])) + gains[0] + balance,
                             *CHORD_GAIN_DB))
    balance = 20 * np.log10(window_rms(later, shifts[1]) / window_rms(earlier, shifts[0])) + gains[1] - gains[0]
    for index, pick in enumerate((earlier, later)):
        add_note(audio, pick, EVENT_AT_S + (gap if index else 0.), end, shifts[index], gains[index])
    first_index, second_index = output_index(first, output_mode), output_index(second, output_mode)
    target[first_index] = target[second_index] = 1
    if abs(balance) > DONT_CARE_BELOW_DB:
        target[output_index(later if balance < 0 else earlier, output_mode)] = -1  # too quiet: neither rewarded nor penalised


def build_event(rng, pool, table, kind, shifts, chords='v1', focus_pairs=False, output_mode='pitch_class'):
    """One example with an event at EVENT_AT_S; target -1 means do not score a very quiet note."""
    audio = np.zeros(round((EVENT_AT_S + .5) * RATE), np.float32)
    end = len(audio) / RATE
    gain = lambda: float(rng.uniform(-6, 0))
    shift = lambda: int(rng.choice(shifts))
    target = np.zeros(len(output_labels(output_mode)), np.float32)
    if kind == 'dyad' and chords == 'realistic':
        first, second = draw_pair(rng, pool, table, False)
        if focus_pairs and output_mode != 'all':
            pair = ((1, 2), (0, 2), (0, 1))[int(rng.choice(3, p=(.5, .35, .15)))]
            eligible = [pick for pick in pool if pick['label'] == pair[0]
                        and any(other['label'] == pair[1] for other in table[False][pick['id']])]
            first = draw(rng, eligible)
            second = draw(rng, [pick for pick in table[False][first['id']] if pick['label'] == pair[1]])
        add_chord(rng, audio, first, second, end, shift, gain, target, output_mode)
    elif kind in ('single', 'dyad'):
        if kind == 'dyad':
            first, second = draw_pair(rng, pool, table, False)
            add_note(audio, second, EVENT_AT_S + float(rng.uniform(0, .01)), end, shift(), gain())
            target[output_index(second, output_mode)] = 1
        else:
            first = draw(rng, pool)
        add_note(audio, first, EVENT_AT_S, end, shift(), gain())
        target[output_index(first, output_mode)] = 1
    elif kind in ('staggered', 'staggered_same_class', 'no_pick'):
        gap = float(rng.uniform(.25, 2.))
        long_enough = lambda pick: pick['limit'] - pick['onset'] > gap + .4
        if kind == 'no_pick':
            ringing = draw(rng, [p for p in pool if long_enough(p)])
        else:
            ringing, new = draw_pair(rng, pool, table, kind == 'staggered_same_class', long_enough)
            add_note(audio, new, EVENT_AT_S, end, shift(), gain())
            target[output_index(new, output_mode)] = 1
        add_note(audio, ringing, EVENT_AT_S - gap, end, shift(), gain())
    return audio, target


def band_features(audio, features='v1', chunk=4096):
    """Causal log band levels per 4 ms hop; 'v1' is band_db (32 ms window for all bands)."""
    if features == 'v1':
        return band_db(audio)
    if features == 'dual':
        return np.concatenate([band_db(audio), band_features(audio, 'multires', chunk)], axis=1)
    count = len(audio) // HOP
    result = np.empty((count, len(BAND_HZ)), np.float32)
    for size, low, high in FEATURES[features]:
        selected = (BAND_HZ >= low) & (BAND_HZ < high)
        window, nfft = np.hanning(size), max(2048, 2 * size)
        positions = BAND_HZ[selected] / (RATE / nfft)
        lower, fraction = positions.astype(int), positions - positions.astype(int)
        padded = np.pad(audio, (size - HOP, 0))
        frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::HOP][:count]
        for start in range(0, count, chunk):
            power = np.abs(np.fft.rfft(frames[start:start + chunk] * window, n=nfft, axis=1)) ** 2 / window.sum() ** 2
            bands = power[:, lower] * (1 - fraction) + power[:, lower + 1] * fraction
            result[start:start + chunk, selected] = 10 * np.log10(bands + 1e-20)
    return result


def event_window(bands, event_s, jitter_s=0., post_ms=96, pre_ms=96):
    pre_s = pre_ms / 1000
    frame = round((event_s - pre_s + jitter_s) * RATE / HOP)
    count = round((pre_s + post_ms / 1000) * RATE / HOP)
    selected = bands[frame:frame + count]
    if frame < 0 or len(selected) != count:
        raise ValueError('Requested event window is outside the available audio')
    if count == WINDOW_FRAMES:
        return selected.reshape(WINDOW_FRAMES // 2, 2, bands.shape[1]).mean(1)
    return np.stack([part.mean(0) for part in np.array_split(selected, WINDOW_FRAMES // 2)])


CAUSAL_CUTOFFS = (12, 15, 18, 21, 24)  # 8 pre-onset + 4/7/10/13/16 post frames = 48/84/120/156/192 ms
CAUSAL_WEIGHTS = (.15, .20, .20, .15, .30)


def to_input(levels, rng=None, chunk=4096, out=None, delta_channel=False, causal_rows=None):
    """Model input: each block of 96 bands becomes one channel, normalised (and augmented) on its own.

    With delta_channel=True (single-block input), appends a second channel of each frame minus the pre-onset mean.
    With causal_rows (int or per-example int array), normalises strictly over frames[:k] and fills frames[k:] with -4.0.
    """
    count = levels.shape[-1] // 96
    channels = count + (1 if delta_channel else 0)
    result = out if out is not None else np.empty(levels.shape[:-1] + (96, channels), np.float32)
    tilt = rng.uniform(-9, 9, (len(levels), 1, 1)) * np.linspace(-.5, .5, 96)[None, None] if rng is not None else None
    rows_arr = np.full(len(levels), int(causal_rows), np.int32) if isinstance(causal_rows, (int, np.integer)) else causal_rows
    # Chunked to bound memory; the random stream matches drawing each channel's noise at once.
    for channel in range(count):
        for start in range(0, len(levels), chunk):
            end = min(start + chunk, len(levels))
            part = levels[start:end, ..., channel * 96:(channel + 1) * 96]
            if rng is not None:
                part = (part + tilt[start:end] + rng.normal(0, .7, part.shape)).astype(np.float32)
            if rows_arr is None:
                result[start:end, ..., channel] = normalize(part)[..., 0]
            else:
                chunk_rows = rows_arr[start:end]
                for k in np.unique(chunk_rows):
                    idx = np.flatnonzero(chunk_rows == k)
                    result[start + idx, :k, :, channel] = normalize(part[idx, :k, :])[..., 0]
                    if k < part.shape[1]:
                        result[start + idx, k:, :, channel] = -4.0
            if delta_channel and channel == 0:
                floored = np.maximum(part, part.max((1, 2), keepdims=True) - 80)
                pre = floored[:, :8].mean(axis=1, keepdims=True)
                result[start:end, ..., count] = (np.clip(floored - pre, -20., 40.) / 20.).astype(np.float32)
    return result


def make_set(rng, pool, scale, windows_per_event, shifts, noise, chords='v1', features='v1', post_ms=96,
             focused=False, output_mode='pitch_class'):
    x, y, kinds = [], [], []
    table = partner_table(pool)
    mix = {'single': 600, 'dyad': 1500, 'staggered': 500, 'staggered_same_class': 200, 'no_pick': 400} if focused else MIX
    for kind, count in mix.items():
        same = kind == 'staggered_same_class'
        if kind != 'single' and kind != 'no_pick' and not any(table[same].values()):
            continue  # small subsets may have no two-string pair for this kind
        for _ in range(max(1, round(count * scale))):
            audio, target = build_event(rng, pool, table, kind, shifts, chords, focused, output_mode)
            audio = audio + noise_bed(rng, noise, len(audio), float(rng.uniform(*TRAIN_NOISE_DB)))
            start = round((EVENT_AT_S - .3) * RATE)
            bands = band_features(audio[start:], features)
            for _ in range(windows_per_event):
                x.append(event_window(bands, .3, float(rng.uniform(*JITTER_S)), post_ms))
                y.append(target)
                kinds.append(kind)
    return np.stack(x), np.stack(y), np.array(kinds)


def build_reference(args):
    if REFERENCE.exists() and any(REFERENCE.iterdir()):
        raise ValueError(f'Refusing to overwrite {REFERENCE}')
    rng = np.random.default_rng(args.seed)
    pool = [pick for pick in load_notes(1.9) if pick['test']]
    table = partner_table(pool)
    scenes = (['single'] * 8 + ['dyad'] * 8 + ['staggered'] * 14 + ['staggered_same_class'] * 3)
    rng.shuffle(scenes)
    track, rows, cursor = [np.zeros(round(.5 * RATE), np.float32)], [], .5

    def note(pick):
        return {'pick': pick['id'], 'label': CLASS_NAMES[pick['label']], 'string': pick['string'], 'fret': pick['fret']}

    for kind in scenes:
        level = float(rng.uniform(-10, 0))
        audio = np.zeros(round(3.5 * RATE), np.float32)
        if kind in ('single', 'dyad'):
            if kind == 'dyad':
                first, second = draw_pair(rng, pool, table, False)
            else:
                first = draw(rng, pool)
            add_note(audio, first, .1, 2.1, 0, level)
            parts, new = [note(first)], [first['label']]
            if kind == 'dyad':
                delay = float(rng.uniform(0, .01))
                add_note(audio, second, .1 + delay, 2.1, 0, level + float(rng.uniform(-6, 0)))
                parts.append({**note(second), 'delay_ms': round(delay * 1000, 1)})
                new.append(second['label'])
            rows.append({'onset_s': round(cursor + .1, 4), 'new': ' '.join(CLASS_NAMES[i] for i in sorted(new)),
                         'ringing_before': '', 'kind': kind, 'notes': json.dumps(parts)})
            audio = audio[:round(2.1 * RATE)]
        else:
            gap = float(rng.uniform(.4, 1.2))
            first, second = draw_pair(rng, pool, table, kind == 'staggered_same_class')
            add_note(audio, first, .1, .1 + gap + 1.5, 0, level)
            add_note(audio, second, .1 + gap, .1 + gap + 1.5, 0, level + float(rng.uniform(-6, 0)))
            rows.append({'onset_s': round(cursor + .1, 4), 'new': CLASS_NAMES[first['label']], 'ringing_before': '',
                         'kind': 'single', 'notes': json.dumps([note(first)])})
            rows.append({'onset_s': round(cursor + .1 + gap, 4), 'new': CLASS_NAMES[second['label']],
                         'ringing_before': CLASS_NAMES[first['label']], 'kind': kind, 'notes': json.dumps([note(second)])})
            audio = audio[:round((.1 + gap + 1.5) * RATE)]
        track += [audio, np.zeros(round(.6 * RATE), np.float32)]
        cursor += len(audio) / RATE + .6
    audio = np.concatenate(track)
    noise_rng = np.random.default_rng(args.seed + 1)
    audio = audio + noise_bed(noise_rng, load_noise('reference'), len(audio), REFERENCE_NOISE_DB)
    audio *= .5 / np.max(np.abs(audio))
    REFERENCE.mkdir(parents=True, exist_ok=True)
    sf.write(REFERENCE / 'reference.wav', audio, RATE, subtype='PCM_24')
    with (REFERENCE / 'reference.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REFERENCE / 'manifest.json').write_text(json.dumps({
        'onsets': len(rows), 'kinds': dict(Counter(row['kind'] for row in rows)), 'duration_s': round(len(audio) / RATE, 1),
        'held_out_notes': sorted(held_out_note_ids()), 'seed': args.seed, 'synthetic': True,
        'label': 'new = pitch classes picked at this onset; ringing_before = still sounding from earlier picks',
        'construction': 'Held-out ACD notes only (last 30% of each ACD recording), mixed in software. Each clip enters '
                        '10 ms before its pick with a 10 ms fade. A second note in a dyad starts within 10 ms of the '
                        f'first. Steady hiss with the pickup noise spectrum at {REFERENCE_NOISE_DB} dBFS RMS before '
                        'normalisation.'}, indent=2))
    print(f'Reference: {len(rows)} onsets, {len(audio) / RATE:.1f} s ->', REFERENCE.resolve())


CHORD_FALSE_WEIGHT = 3.
CHORD_MISS_THREE_WEIGHT, CHORD_MISS_FOUR_WEIGHT = .75, .5


def chord_error_weights(truth):
    cardinality = np.count_nonzero(truth, axis=-1, keepdims=True)
    missed = np.where(cardinality >= 4, CHORD_MISS_FOUR_WEIGHT,
                      np.where(cardinality == 3, CHORD_MISS_THREE_WEIGHT, 1.))
    false = np.where(cardinality >= 2, CHORD_FALSE_WEIGHT, 1.)
    return missed, false


def build_model(tf, channels=1, outputs=3, widths=(8, 16, 24), asymmetric_chords=False,
                chord_false_weight=2., chord_miss_three_weight=.85, chord_miss_four_weight=.75, *,
                batch_norm=False, freq_pools=(2, 2, 2), kernel_freq=5, hidden_dense=0,
                single_false_weight=1.):
    inputs = tf.keras.Input((WINDOW_FRAMES // 2, 96, channels))
    hidden = inputs
    for filters, fpool in zip(widths, freq_pools):
        if batch_norm:
            hidden = tf.keras.layers.Conv2D(filters, (3, kernel_freq), padding='same', use_bias=False)(hidden)
            hidden = tf.keras.layers.BatchNormalization()(hidden)
            hidden = tf.keras.layers.ReLU()(hidden)
        else:
            hidden = tf.keras.layers.Conv2D(filters, (3, kernel_freq), padding='same', activation='relu')(hidden)
        hidden = tf.keras.layers.MaxPooling2D((2, fpool))(hidden)
    if hidden_dense:
        # Pool remaining time steps before a small hidden dense head so total params stay device-sized.
        hidden = tf.keras.layers.AveragePooling2D((hidden.shape[1], 1))(hidden)
        hidden = tf.keras.layers.Dropout(.3)(tf.keras.layers.Flatten()(hidden))
        hidden = tf.keras.layers.Dense(hidden_dense, activation='relu')(hidden)
        hidden = tf.keras.layers.Dropout(.2)(hidden)
    else:
        hidden = tf.keras.layers.Dropout(.3)(tf.keras.layers.Flatten()(hidden))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(outputs)(hidden))

    def masked_loss(truth, logits):
        known = tf.cast(truth >= 0, logits.dtype)
        loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.clip_by_value(truth, 0., 1.), logits=logits)
        if asymmetric_chords:
            cardinality = tf.reduce_sum(tf.cast(truth != 0, logits.dtype), -1, keepdims=True)
            missed = tf.where(cardinality >= 4, chord_miss_four_weight,
                              tf.where(cardinality == 3, chord_miss_three_weight, 1.))
            false = tf.where(cardinality >= 2, chord_false_weight, single_false_weight)
            loss *= tf.where(truth > 0, missed, false)
        return tf.reduce_sum(loss * known, -1) / tf.maximum(tf.reduce_sum(known, -1), 1.)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=masked_loss)
    return model


def streamed_batches(tf, inputs, targets, batch_size):
    from keras.src.trainers.data_adapters.array_data_adapter import ArrayDataAdapter

    adapter = ArrayDataAdapter(np.arange(len(inputs)), batch_size=batch_size, shuffle=True)

    def gather(indices):
        features, labels = tf.numpy_function(lambda batch: (inputs[batch], targets[batch]),
                                            [indices], (tf.as_dtype(inputs.dtype), tf.as_dtype(targets.dtype)))
        features.set_shape((None, *inputs.shape[1:]))
        labels.set_shape((None, *targets.shape[1:]))
        return features, labels

    return (adapter.get_tf_dataset().map(gather)
            .apply(tf.data.experimental.assert_cardinality(adapter.num_batches)).prefetch(1))


def train(tf, train_set, val_set, seed, epochs, widths=(8, 16, 24), asymmetric_chords=False,
          chord_false_weight=2., chord_miss_three_weight=.85, chord_miss_four_weight=.75, *,
          stream_batches=False, lr_decay=False, delta_channel=False, batch_norm=False,
          freq_pools=(2, 2, 2), kernel_freq=5, hidden_dense=0, single_false_weight=1.,
          causal_mask=False):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    channels = train_set[0].shape[-1] // 96 + (1 if delta_channel else 0)
    model = build_model(tf, channels, train_set[1].shape[-1], widths, asymmetric_chords,
                        chord_false_weight, chord_miss_three_weight, chord_miss_four_weight,
                        batch_norm=batch_norm, freq_pools=freq_pools,
                        kernel_freq=kernel_freq, hidden_dense=hidden_dense,
                        single_false_weight=single_false_weight)
    rng = np.random.default_rng(seed)
    best, weights, wait, history = np.inf, None, 0, []
    val_rows = np.array([CAUSAL_CUTOFFS[i % len(CAUSAL_CUTOFFS)] for i in range(len(val_set[0]))], np.int32) if causal_mask else None
    inputs, validation = None, (to_input(val_set[0], delta_channel=delta_channel, causal_rows=val_rows), val_set[1])
    for _ in range(epochs):
        train_rows = rng.choice(CAUSAL_CUTOFFS, size=len(train_set[0]), p=CAUSAL_WEIGHTS) if causal_mask else None
        inputs = to_input(train_set[0], rng, out=inputs, delta_channel=delta_channel, causal_rows=train_rows)
        if stream_batches:
            batches = streamed_batches(tf, inputs, train_set[1], 64)
            result = model.fit(batches, epochs=1, verbose=0, validation_data=validation).history
        else:
            result = model.fit(inputs, train_set[1], batch_size=64, epochs=1, verbose=0,
                               validation_data=validation).history
        history.append(float(result['val_loss'][0]))
        if history[-1] < best - 1e-4:
            best, weights, wait = history[-1], model.get_weights(), 0
        else:
            wait += 1
            if lr_decay and wait in (3, 6):
                model.optimizer.learning_rate.assign(model.optimizer.learning_rate * .5)
            if wait >= 8:
                break
    model.set_weights(weights)
    return model, len(history), int(np.argmin(history)) + 1


def predict_probability(model, audio, onsets, features='v1', post_ms=96, causal_rows=None, pre_ms=96):
    padded = np.concatenate([np.zeros(round(.3 * RATE), np.float32), audio, np.zeros(round(.3 * RATE), np.float32)])
    bands = band_features(padded, features)
    windows = np.stack([event_window(bands, onset + .3, post_ms=post_ms, pre_ms=pre_ms) for onset in onsets])
    delta_channel = windows.shape[-1] == 96 and model.input_shape[-1] == 2
    return 1 / (1 + np.exp(-model(to_input(windows, delta_channel=delta_channel, causal_rows=causal_rows),
                                  training=False).numpy()))


def predict(model, audio, onsets, threshold=.5, features='v1', post_ms=96, pre_ms=96):
    return predict_probability(model, audio, onsets, features, post_ms, pre_ms=pre_ms) >= threshold


def names(row):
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
    truth = np.array([[name in row['new'].split() for name in CLASS_NAMES] for row in rows])
    onsets = np.array([float(row['onset_s']) for row in rows])
    kinds = np.array([row['kind'] for row in rows])
    pool = training_notes(args.pool, args.acd_fraction)
    assert not {part['pick'] for row in rows for part in json.loads(row['notes'])} & {p['id'] for p in pool}
    rng = np.random.default_rng(args.seed)
    clips = sorted({p['id'].rsplit('#', 1)[0] for p in pool})
    validation_clips = {clip for clip in clips if rng.random() < .2}
    train_pool = [p for p in pool if p['id'].rsplit('#', 1)[0] not in validation_clips]
    val_pool = [p for p in pool if p['id'].rsplit('#', 1)[0] in validation_clips]
    noise = load_noise('train')
    train_set = make_set(rng, train_pool, 1., 4, [0, 1, 2], noise, args.chords, args.features, args.post_ms,
                         args.focused, args.output_mode)
    val_set = make_set(np.random.default_rng(args.seed + 1), val_pool, .25, 2, [0], noise,
                       args.chords, args.features, args.post_ms, output_mode=args.output_mode)
    played = np.array(['+'.join(sorted(f'{NOTE_NAMES[(OPEN_MIDI[n["string"] - 1] + n["fret"]) % 12]}'
                                        f'{(OPEN_MIDI[n["string"] - 1] + n["fret"]) // 12 - 1}'
                                        for n in json.loads(row['notes']))) for row in rows])
    if args.output_mode == 'pitch_class':
        truth = np.array([[name in row['new'].split() for name in CLASS_NAMES] for row in rows])
    else:
        truth = np.zeros((len(rows), len(ABSOLUTE_MIDI)), dtype=bool)
        for index, row in enumerate(rows):
            for note in json.loads(row['notes']):
                pitch = OPEN_MIDI[note['string'] - 1] + note['fret']
                truth[index, ABSOLUTE_MIDI.index(pitch)] = True
    raw = [onset for onset, _ in detect_onsets(reference, DETECTOR_THRESHOLD)]
    detected = merge_onsets(raw)
    out.mkdir(parents=True, exist_ok=True)
    report = {'reference': str(REFERENCE), 'pool': args.pool, 'output_mode': args.output_mode,
              'output_notes': CLASS_NAMES if args.output_mode == 'pitch_class' else ABSOLUTE_NAMES,
              'acd_fraction': args.acd_fraction, 'onsets': len(rows),
              'chords': args.chords, 'features': args.features, 'dont_care_labels': int((train_set[1] < 0).sum()),
              'post_ms': args.post_ms, 'focused': args.focused,
              'temporal_reduction': '96 ms before plus post_ms after, averaged into 24 time bins; fixed model size',
              'validation_rng_seed': args.seed + 1,
              'kinds': dict(Counter(kinds)),
              'train_picks_by_position': dict(sorted(Counter(
                  f'midi {midi(p)} string {p["string"]} fret {p["fret"]} {p["source"]}' for p in pool).items())),
              'train_windows': len(train_set[1]), 'train_kinds': dict(Counter(train_set[2])),
              'validation_windows': len(val_set[1]), 'detector_threshold': DETECTOR_THRESHOLD,
              'detections_raw': len(raw), 'detections_after_merge': len(detected), 'merge_s': MERGE_S, 'seeds': {},
              'limitations': [
                  'Synthetic reference: held-out ACD notes mixed in software.',
                  'Held-out notes are the last 30% of each ACD recording; the first 70% are used for training.',
                  'Validation picks come from the training notes; the decision threshold is tuned on them.',
                  'Pitch classes only.']}
    table = []
    for seed in args.seeds:
        model, epochs, best = train(tf, train_set, val_set, seed, args.epochs)
        model.save(out / f'float_seed{seed}.keras')
        if seed == args.seeds[0]:
            model.save(out / 'float.keras')
        val_probability = 1 / (1 + np.exp(-model(to_input(val_set[0]), training=False).numpy()))
        val_truth, val_known = val_set[1] > .5, val_set[1] >= 0
        threshold = max(THRESHOLDS, key=lambda t: np.mean(np.all(((val_probability >= t) == val_truth) | ~val_known, axis=1)))
        val_exact = np.all(((val_probability >= threshold) == val_truth) | ~val_known, axis=1)
        predicted = predict(model, reference, onsets, threshold, args.features, args.post_ms)
        exact = np.all(predicted == truth, axis=1)
        pitch_class_exact = np.all(to_pitch_classes(predicted, args.output_mode) ==
                       to_pitch_classes(truth, args.output_mode), axis=1)
        result = {'epochs': epochs, 'best_epoch': best, 'threshold': float(threshold),
              'exact_new_set': float(exact.mean()), 'exact_pitch_class_set': float(pitch_class_exact.mean()),
                  'validation_exact': float(val_exact.mean()),
                  'validation_chord_exact': float(val_exact[val_set[2] == 'dyad'].mean()),
                  'exact_by_kind': {kind: float(exact[kinds == kind].mean()) for kind in sorted(set(kinds))},
                  'exact_by_played_notes': {name: [int(exact[played == name].sum()), int((played == name).sum())]
                                            for name in sorted(set(played))},
                  'note_precision': float((predicted & truth).sum() / max(predicted.sum(), 1)),
                  'note_recall': float((predicted & truth).sum() / truth.sum()),
                  'ringing_note_reported_as_new': int(sum(
                      predicted[i, CLASS_NAMES.index(name)] and not truth[i, CLASS_NAMES.index(name)]
                      for i, row in enumerate(rows) for name in row['ringing_before'].split()))
                  if args.output_mode == 'pitch_class' else 0}
        for index, row in enumerate(rows):
            table.append({'seed': seed, 'onset_s': row['onset_s'], 'kind': row['kind'], 'ringing_before': row['ringing_before'],
                          'played': played[index], 'true_new': row['new'],
                          'predicted_new': output_names(predicted[index], args.output_mode),
                          'pitch_class_correct': bool(pitch_class_exact[index])})
        if detected:
            found = predict(model, reference, detected, threshold, args.features, args.post_ms)
            remaining, hits = list(range(len(detected))), []
            for index, onset in enumerate(onsets):
                near = [j for j in remaining if abs(detected[j] - onset) <= MATCH_S]
                if near:
                    match = min(near, key=lambda j: abs(detected[j] - onset))
                    remaining.remove(match)
                    hits.append((index, match))
            matched = {index for index, _ in hits}
            result['pipeline'] = {
                'onsets_detected': len(hits), 'onsets_missed': len(rows) - len(hits),
                'missed_by_kind': dict(Counter(kinds[i] for i in range(len(rows)) if i not in matched)),
                'exact_new_set_when_detected': float(np.mean([np.all(found[j] == truth[i]) for i, j in hits])),
                'extra_onsets': len(remaining), 'extra_onsets_reporting_notes': int(sum(found[j].any() for j in remaining))}
        report['seeds'][str(seed)] = result
        print('SEED', seed, json.dumps(result), flush=True)
    keys = ('exact_new_set', 'exact_pitch_class_set', 'note_precision', 'note_recall')
    report['mean'] = {key: float(np.mean([report['seeds'][str(s)][key] for s in args.seeds])) for key in keys}
    report['mean']['exact_by_kind'] = {kind: float(np.mean([report['seeds'][str(s)]['exact_by_kind'][kind] for s in args.seeds]))
                                       for kind in sorted(set(kinds))}
    (out / 'scores.json').write_text(json.dumps(report, indent=2))
    with (out / 'reference_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('MEAN', json.dumps(report['mean']), flush=True)
    print('Saved', out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('reference', 'train'))
    parser.add_argument('--pool', choices=('acd', 'acd_old', 'acd_old_same', 'acd_old_other', 'old', 'acd_v2', 'acd_v2_old'),
                        default='acd',
                        help='Training notes: ACD only, or ACD plus older in-scope recordings (all, at ACD positions, '
                             'or at other positions with the same count)')
    parser.add_argument('--acd-fraction', type=float, default=1., help='Share of the ACD training notes to use')
    parser.add_argument('--date', default='20261030', help='Suffix of the default output folder')
    parser.add_argument('--chords', choices=('v1', 'realistic'), default='v1',
                        help='v1: second note 0-10 ms later; realistic: pinches/strums, wide balance, quiet notes ignored')
    parser.add_argument('--features', choices=('v1', 'dual', *FEATURES), default='v1',
                        help='v1: 32 ms window for all bands; multires/low1024: longer windows for low bands; '
                             'dual: v1 and multires as two input channels')
    parser.add_argument('--out')
    parser.add_argument('--post-ms', type=int, choices=(96, 144, 192, 288), default=96)
    parser.add_argument('--focused', action='store_true', help='1500 dyads, biased toward CD/AD; total remains 3200')
    parser.add_argument('--output-mode', choices=('pitch_class', 'absolute'), default='pitch_class',
                        help='pitch_class predicts A/C/D; absolute predicts the six MIDI notes A2/A3/C3/C4/D3/D4')
    parser.add_argument('--seed', type=int, default=20261029)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=60)
    args = parser.parse_args()
    output_suffix = f'_{args.date}' if args.output_mode == 'pitch_class' else f'_absolute_{args.date}'
    args.out = args.out or (f'artifacts/acd_events_{args.pool}{output_suffix}' if args.acd_fraction == 1 else
                            f'artifacts/acd_events_{args.pool}_{round(args.acd_fraction * 100)}pct{output_suffix}')
    build_reference(args) if args.command == 'reference' else run_training(args)


if __name__ == '__main__':
    main()
