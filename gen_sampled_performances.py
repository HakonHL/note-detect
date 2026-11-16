#!/usr/bin/env python3
"""Generate continuous performances by mixing real single-note guitar recordings (pickup samples)."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from fft_chroma import RATE, HOP
from gen_chords import OPEN_STRINGS
from gen_notes import NOTE_NAMES, pick_set, sample_voicing
from gen_performances import active_notes, write_csv

REFERENCE_PEAK_DB = -20.0
PREROLL = .010
GESTURES = ['strum', 'rhythm_strum', 'arpeggio', 'single', 'repick', 'overlap_change']
GESTURE_WEIGHTS = [.22, .10, .25, .12, .10, .21]
TRAIN_PICKS = {0, 1}
HELD_OUT_PICKS = {2}


@dataclass
class Sample:
    file: str
    kind: str
    track: str
    string: int
    fret: int
    pick_index: int
    audio: np.ndarray
    picks_s: list

    @property
    def seconds(self):
        return len(self.audio) / RATE


class Library:
    """Single-note recordings resampled to 16 kHz and level-matched per recording track."""

    def __init__(self, long_dir, short_dir):
        self.by_file, self.long, self.short, self.repick = {}, defaultdict(list), defaultdict(list), {}
        self.manifests = []
        self._load(Path(long_dir), 'notes_full.csv', 'full', self.long)
        self._load(Path(short_dir), 'notes.csv', 'short', self.short)
        self._load(Path(long_dir), 'repick_clips.csv', 'repick', None)

    def _load(self, root, csv_name, kind, target):
        path = root / csv_name
        self.manifests.append(path)
        rows = list(csv.DictReader(path.open()))
        picks = defaultdict(list)
        if kind == 'repick':
            for row in csv.DictReader((root / 'repick_picks.csv').open()):
                picks[row['file']].append(float(row['time_in_clip_s']))
            self.manifests.append(root / 'repick_picks.csv')
        reference = {}
        for track in {row['track'] for row in rows}:
            reference[track] = float(np.median([float(r['attack_peak_dbfs']) for r in rows if r['track'] == track]))
        for row in rows:
            audio, rate = sf.read(root / row['file'], dtype='float32')
            if rate != 48000:
                raise ValueError(f'Unexpected sample rate in {row["file"]}')
            audio = resample_poly(audio, 1, 3).astype(np.float32)
            audio *= 10 ** ((REFERENCE_PEAK_DB - reference[row['track']]) / 20)
            sample = Sample(f'{kind}:{row["file"]}', kind, row['track'], int(row['string']), int(row['fret']),
                            int(row.get('pick_index') or 0), audio, sorted(picks.get(row['file'], [])))
            self.by_file[sample.file] = sample
            if kind == 'repick':
                self.repick[(sample.string, sample.fret)] = sample
            else:
                target[(sample.string, sample.fret)].append(sample)

    def choose(self, string, fret, hold, rng, allowed_picks):
        long = [s for s in self.long.get((string, fret), []) if s.pick_index in allowed_picks]
        short = self.short.get((string, fret), [])
        if long and (not short or hold > 2.5 or rng.random() < .75):
            return rng.choice(long)
        return rng.choice(short or long)


def hold_time(rng):
    kind = rng.random()
    if kind < .25:
        return rng.uniform(.15, .6)
    if kind < .65:
        return rng.uniform(.6, 2.5)
    return rng.uniform(2.5, 10)


def release_fade(rng):
    """Release ramp length: mostly a grip release of 20-200 ms, occasionally a slow lift."""
    return float(np.exp(rng.uniform(np.log(.02), np.log(.2)))) if rng.random() < .85 else rng.uniform(.2, .5)


def plan_sampled(duration, seed, lib, allowed_picks):
    rng = random.Random(seed)
    limit = duration - .5
    events, sections = [], []

    def add(scene, string, fret, start, end, db, style='grip', repick=False, sample=None):
        start = round(start * RATE) / RATE
        if sample is None:
            sample = (lib.repick.get((string + 1, fret)) if repick
                      else lib.choose(string + 1, fret, end - start, rng, allowed_picks))
        if sample is None:
            return None
        usable = sample.seconds - PREROLL - .01
        natural = end - start > usable
        end = min(end, start + usable, limit)
        if end - start < .1:
            return None
        end = round(end * RATE) / RATE
        if natural and end < limit:
            style = 'sample_end'
        fade = rng.uniform(.08, .25) if style == 'sample_end' else release_fade(rng)
        event = {'string': string + 1, 'fret': fret, 'midi': OPEN_STRINGS[string] + fret, 'start_s': start,
                 'end_s': end, 'technique': scene, 'sample': sample.file,
                 'gain_db': round(db + rng.uniform(-2, 2), 2), 'release_style': style,
                 'fade_s': round(min(fade, .6 * (end - start)), 4)}
        if repick:
            event['picks_s'] = [round(start + t - PREROLL, 4) for t in sample.picks_s if start + t - PREROLL < end - .05]
        events.append(event)
        return event

    def common_hold(samples_with_offsets, hold):
        """Usually release while every note still rings; sometimes hold on so the shorter recordings die out first."""
        room = min(sample.seconds - PREROLL - .01 - offset for sample, offset in samples_with_offsets)
        return min(hold, max(room, .3)) if rng.random() < .7 else hold

    def strum(scene, frets, start, hold, db, early=True):
        strings = [s for s, fret in enumerate(frets) if fret is not None]
        order = strings if rng.random() < .5 else strings[::-1]
        spread = rng.uniform(.006, .035) if rng.random() < .8 else rng.uniform(.04, .09)
        early_strings = set()
        if early and len(strings) >= 3 and hold > .5 and rng.random() < .15:
            early_strings = set(rng.sample(strings, rng.randint(1, 2)))
        samples = {s: lib.choose(s + 1, frets[s], hold, rng, allowed_picks) for s in order}
        hold = common_hold([(samples[s], i * spread) for i, s in enumerate(order) if s not in early_strings] or
                           [(samples[order[0]], 0)], hold)
        end = start + hold
        for index, string in enumerate(order):
            note_start = start + index * spread
            if string in early_strings:
                add(scene, string, frets[string], note_start,
                    note_start + max(.12, hold - rng.uniform(.15, min(1.5, hold * .6))), db, 'early',
                    sample=samples[string])
            else:
                add(scene, string, frets[string], note_start, end + rng.uniform(0, .012), db, sample=samples[string])
        return end

    def chord(categories, weights):
        category = rng.choices(categories, weights=weights)[0]
        max_fret = 12 if rng.random() < .85 else 22
        if category == 'single':
            string, fret = rng.randrange(6), rng.randrange(max_fret + 1)
            frets = [None] * 6
            frets[string] = fret
            return NOTE_NAMES[(OPEN_STRINGS[string] + fret) % 12], frets
        for _ in range(100):
            label, pcs, lo, hi, low = pick_set(category, rng)
            voicing = sample_voicing(pcs, lo, hi, rng, max_fret=max_fret, low_strings=low)
            if voicing is not None:
                return label, voicing[0]
        raise RuntimeError('Could not sample a playable voicing')

    start = .5 + rng.uniform(0, 1.0)
    while start + 1.0 < limit:
        scene = rng.choices(GESTURES, weights=GESTURE_WEIGHTS)[0]
        db = rng.uniform(-6, 2)
        before = len(events)
        if scene == 'strum':
            label, frets = chord(['single', 'power', 'triad', 'tetrad', 'random'], [.1, .15, .35, .25, .15])
            category = 'chord'
            strum(scene, frets, start, hold_time(rng), db)
        elif scene == 'rhythm_strum':
            label, frets = chord(['power', 'triad', 'tetrad', 'random'], [.2, .4, .3, .1])
            category = 'chord'
            interval = rng.uniform(.22, .9)
            for number in range(rng.randint(2, 5)):
                last = number == 0
                hold = hold_time(rng) if last else interval * rng.uniform(.6, .95)
                strum(scene, frets, start + number * interval, hold, db + rng.uniform(-3, 2), early=False)
        elif scene == 'arpeggio':
            label, frets = chord(['power', 'triad', 'tetrad', 'random'], [.1, .4, .35, .15])
            category = 'chord'
            strings = [s for s, fret in enumerate(frets) if fret is not None]
            pattern = rng.choice(['up', 'down', 'bounce', 'cycle'])
            if pattern == 'up' or len(strings) < 3:
                sequence = strings
            elif pattern == 'down':
                sequence = strings[::-1]
            elif pattern == 'bounce':
                sequence = strings + strings[-2:0:-1]
            else:
                middle = strings[1:]
                sequence = [strings[0], middle[-1], middle[len(middle) // 2], middle[-1]] * rng.randint(1, 2)
            spacing = rng.uniform(.09, .5)
            ring = rng.random() < .7
            end = start + len(sequence) * spacing + hold_time(rng)
            samples = [lib.choose(s + 1, frets[s], end - start, rng, allowed_picks) for s in sequence]
            if ring:
                last = {s: (n, samples[n]) for n, s in enumerate(sequence)}
                end = start + common_hold([(sample, n * spacing) for n, sample in last.values()], end - start)
            for number, string in enumerate(sequence):
                note_start = start + number * spacing
                note_end = end if ring else note_start + spacing * rng.uniform(.8, 2.2)
                add(scene, string, frets[string], note_start, note_end + rng.uniform(0, .012), db + rng.uniform(-2, 2),
                    'grip' if ring else 'staccato', sample=samples[number])
        elif scene == 'single':
            category = 'single'
            time_at, names = start, []
            for _ in range(rng.choices([1, 2, 3, 4, 5], weights=[.55, .15, .12, .1, .08])[0]):
                string, fret = rng.randrange(6), rng.randrange(23)
                hold = hold_time(rng)
                if add(scene, string, fret, time_at, time_at + hold, db):
                    names.append(NOTE_NAMES[(OPEN_STRINGS[string] + fret) % 12])
                time_at += hold * rng.uniform(.7, 1.0)
            label, frets = ' '.join(names), [None] * 6
        elif scene == 'repick':
            category = 'chord'
            label, frets = chord(['single', 'power', 'triad'], [.45, .2, .35])
            playable = [s for s, fret in enumerate(frets) if fret is not None and fret <= 11]
            if not playable:
                string, fret = rng.randrange(6), rng.randrange(12)
                frets, playable = [None] * 6, [string]
                frets[string] = fret
                label = NOTE_NAMES[(OPEN_STRINGS[string] + fret) % 12]
            chosen = rng.sample(playable, min(len(playable), rng.randint(1, 3)))
            end = start + rng.uniform(4, 14)
            for string in chosen:
                add(scene, string, frets[string], start + rng.uniform(0, .03), end + rng.uniform(0, .012), db, repick=True)
            frets = [fret if s in chosen else None for s, fret in enumerate(frets)]
        else:
            label_a, frets_a = chord(['power', 'triad', 'tetrad', 'random'], [.15, .4, .3, .15])
            label_b, frets_b = chord(['power', 'triad', 'tetrad', 'random'], [.15, .4, .3, .15])
            category, label = 'chord_change', f'{label_a} > {label_b}'
            gap = rng.uniform(1.0, 4.0)
            strum(scene, frets_a, start, gap + rng.uniform(-.03, 1.6), db, early=False)
            strum(scene, frets_b, start + gap, hold_time(rng), db + rng.uniform(-2, 2))
            frets = frets_b
        added = events[before:]
        if not added:
            start += .5
            continue
        end = max(e['end_s'] for e in added)
        sections.append({'start_s': round(start, 3), 'end_s': round(end, 3), 'technique': scene,
                         'category': category, 'label': label, 'frets_low_to_high': frets})
        if rng.random() < .2:
            start = max(start + 1.0, end - rng.uniform(.3, 2.0))
        elif rng.random() < .1:
            start = end + rng.uniform(2, 5)
        else:
            start = end + rng.uniform(.2, 2.0)
    # A re-picked string is damped by the new pick instead of ringing through it.
    for string in range(1, 7):
        notes = sorted([e for e in events if e['string'] == string], key=lambda e: e['start_s'])
        for previous, following in zip(notes, notes[1:]):
            if previous['end_s'] > following['start_s'] - .01:
                previous['end_s'] = following['start_s']  # no label gap: the string keeps ringing through the re-pick
                previous['release_style'] = 'restrike'
                previous['fade_s'] = round(min(rng.uniform(.01, .03), .6 * (previous['end_s'] - previous['start_s'])), 4)
                if 'picks_s' in previous:
                    previous['picks_s'] = [t for t in previous['picks_s'] if t < previous['end_s'] - .05]
    events[:] = [e for e in events if e['end_s'] - e['start_s'] >= .08]
    events.sort(key=lambda e: (e['start_s'], e['string']))
    return events, sections


def plan_targeted(duration, seed, lib, allowed_picks, sparse=False, dynamic=False):
    rng = random.Random(seed)
    events, sections = [], []
    limit = duration - .5
    start = .6
    carry_frets = None
    modes = ['alternating_strum', 'selective_repick', 'partial_strum', 'sustain_negative', 'release_negative']
    if sparse:
        modes = ['layered_repick', 'selective_repick', 'alternating_strum', 'sustain_negative', 'release_negative']
    if dynamic:
        modes = ['pedal_melody', 'moving_voice', 'layered_repick', 'selective_repick',
                 'alternating_strum', 'sustain_negative', 'release_negative']
    while start + 2 < limit:
        weights = [.35, .25, .15, .08, .04, .07, .06] if dynamic else (
            [.5, .2, .08, .12, .1] if sparse else [.3, .3, .15, .15, .1])
        mode = rng.choices(modes, weights)[0]
        string_count = rng.choices([1, 2, 3, 4, 5, 6], [.3, .3, .25, .1, .025, .025])[0] if sparse else None
        for _ in range(100):
            if carry_frets is not None:
                frets = carry_frets
                carry_frets = None
                string_count = sum(fret is not None for fret in frets)
                label = ' '.join(NOTE_NAMES[pitch] for pitch in sorted({
                    (OPEN_STRINGS[string] + fret) % 12 for string, fret in enumerate(frets) if fret is not None}))
                break
            if string_count == 1:
                string, fret = rng.randrange(6), rng.randrange(12)
                frets = [None] * 6
                frets[string] = fret
                label = NOTE_NAMES[(OPEN_STRINGS[string] + fret) % 12]
                break
            label, pitches, low, high, bass = pick_set(rng.choice(['power', 'triad', 'tetrad']), rng)
            if string_count is not None:
                if len(pitches) > string_count:
                    continue
                low = high = string_count
            voicing = sample_voicing(pitches, low, high, rng, max_fret=11, low_strings=bass)
            if voicing is not None:
                frets = voicing[0]
                break
        else:
            raise ValueError('Could not choose a targeted voicing')
        strings = [string for string, fret in enumerate(frets) if fret is not None]
        samples = {string: rng.choice([sample for sample in lib.long[(string + 1, frets[string])]
                                      if sample.pick_index in allowed_picks]) for string in strings}
        common_room = min(sample.seconds - PREROLL - .03 for sample in samples.values())
        hold = min(rng.uniform(3, 9), common_room, limit - start)
        if hold < 1:
            start += .5
            continue
        end = start + hold
        first_event = len(events)
        base_db = rng.uniform(-5, 1)

        def add(string, time, gain, direction, fret=None, until=None):
            time = round(time * RATE) / RATE
            note_fret = frets[string] if fret is None else fret
            sample = samples[string] if note_fret == frets[string] else rng.choice([
                item for item in lib.long[(string + 1, note_fret)] if item.pick_index in allowed_picks])
            note_end = min(end if until is None else min(until, end), time + sample.seconds - PREROLL - .02)
            if note_end - time < .08:
                return
            fade = min(release_fade(rng), .5 * (note_end - time))
            events.append({'string': string + 1, 'fret': note_fret,
                'midi': OPEN_STRINGS[string] + note_fret, 'start_s': time,
                'end_s': round(note_end * RATE) / RATE, 'technique': mode,
                'sample': sample.file, 'gain_db': round(gain, 2),
                'release_style': 'grip', 'fade_s': round(fade, 4), 'direction': direction})

        def strike(time, order, gain, direction):
            spacing = rng.uniform(.006, .025)
            for number, string in enumerate(order):
                add(string, time + number * spacing, gain + rng.uniform(-1.5, 1.5), direction)

        if mode in ('pedal_melody', 'moving_voice'):
            melody_string = rng.choice(strings[1:] or strings)
            for number, string in enumerate(strings):
                if string != melody_string:
                    add(string, start + number * .04, base_db + rng.uniform(-2, 2), 'single')
            time = start + (rng.uniform(.15, .4) if len(strings) > 1 else 0)
            fret = frets[melody_string]
            while time < end - .15:
                spacing = rng.uniform(.25, .85)
                add(melody_string, time, base_db + rng.uniform(-8, 2), 'single', fret=fret,
                    until=time + spacing * rng.uniform(.65, 1.25))
                step = rng.choice([-5, -3, -2, 2, 3, 5])
                fret = max(0, min(11, fret + step))
                time += spacing
            if len(strings) > 1 and rng.random() < .35:
                add(strings[0], start + hold * rng.uniform(.45, .7), base_db - rng.uniform(1, 8), 'single')
        elif mode == 'alternating_strum':
            spacing = rng.uniform(.22, .75)
            count = max(2, min(8, int((hold - .3) / spacing)))
            for number in range(count):
                order = strings if number % 2 == 0 else strings[::-1]
                gain = base_db + (0 if number % 2 == 0 else rng.uniform(-5, 0))
                strike(start + number * spacing + rng.uniform(0, .012), order, gain,
                       'down' if number % 2 == 0 else 'up')
        elif mode in ('selective_repick', 'layered_repick'):
            chosen = rng.sample(strings, min(2, len(strings)))
            if mode == 'layered_repick':
                order = rng.sample(strings, len(strings))
                spacing = min(rng.uniform(.12, .4), hold * .25 / max(len(strings) - 1, 1))
                for number, string in enumerate(order):
                    add(string, start + number * spacing, base_db + rng.uniform(-2, 2), 'single')
            else:
                strike(start, strings, base_db, 'down')
            for number, fraction in enumerate((.4, .62, .82) if mode == 'layered_repick' else (.3, .58, .8)):
                string = chosen[number % len(chosen)]
                add(string, start + hold * fraction, base_db - rng.uniform(3, 14), 'single')
        elif mode == 'partial_strum':
            strike(start, strings, base_db, 'down')
            for number, fraction in enumerate((.35, .7)):
                subset = strings[-max(1, len(strings) // 2):] if number == 0 else strings[:max(1, len(strings) // 2)]
                strike(start + hold * fraction, subset[::-1], base_db - rng.uniform(0, 8), 'up_partial')
        else:
            if sparse:
                spacing = min(.2, hold * .2 / max(len(strings) - 1, 1))
                for number, string in enumerate(strings):
                    add(string, start + number * spacing, base_db, 'single')
            else:
                strike(start, strings, base_db, 'down')
            if mode == 'release_negative':
                for event in events[first_event:]:
                    event['end_s'] = round((start + hold * rng.uniform(.45, 1)) * RATE) / RATE
                    event['fade_s'] = min(event['fade_s'], .5 * (event['end_s'] - event['start_s']))
        sections.append({'start_s': start, 'end_s': end, 'technique': mode, 'category': 'targeted',
                         'label': label, 'frets_low_to_high': frets})
        if sparse:
            sections[-1]['string_count'] = len(strings)
        if dynamic and mode != 'release_negative' and hold > 2 and rng.random() < .35:
            start = end - min(rng.uniform(.3, 1.1), hold * .3)
            shift = rng.choice([-2, 0, 2])
            carry_frets = [None if fret is None else max(0, min(11, fret + shift)) for fret in frets]
        else:
            start = end + rng.uniform(.4, 1.4)
    for string in range(1, 7):
        notes = sorted([event for event in events if event['string'] == string], key=lambda event: event['start_s'])
        for previous, following in zip(notes, notes[1:]):
            if previous['end_s'] >= following['start_s']:
                if dynamic and previous['midi'] != following['midi']:
                    previous['end_s'] = following['start_s']
                    previous['fade_s'] = min(.01, .5 * (previous['end_s'] - previous['start_s']))
                    previous['release_style'] = 'fret_change'
                    continue
                overlap = min(rng.uniform(.02, .035), previous['end_s'] - following['start_s'],
                              .5 * (following['end_s'] - following['start_s']))
                previous['audio_end_s'] = following['start_s'] + overlap
                previous['restrike_crossfade_s'] = overlap
                following['blend_in_s'] = overlap
                previous['end_s'] = following['start_s']
                previous['fade_s'] = min(rng.uniform(.005, .015), .5 * (previous['end_s'] - previous['start_s']))
                previous['release_style'] = 'restrike'
    events.sort(key=lambda event: (event['start_s'], event['string']))
    return events, sections


def render_sample_event(event, sample, size):
    place = round((event['start_s'] - PREROLL) * RATE)
    audio_end = event.get('audio_end_s', event['end_s'])
    count = min(round((audio_end - event['start_s'] + PREROLL) * RATE), len(sample.audio), size - place)
    if count <= 0:
        return place, np.empty(0)
    segment = sample.audio[:count].astype(np.float64) * 10 ** (event['gain_db'] / 20)
    envelope = np.ones(count)
    attack = min(round(.003 * RATE), count)
    envelope[:attack] = np.linspace(0, 1, attack)
    incoming = round(event.get('blend_in_s', 0) * RATE)
    if incoming:
        onset = min(round(PREROLL * RATE), count)
        stop = min(onset + incoming, count)
        envelope[:onset] = 0
        envelope[onset:stop] *= np.sin(np.linspace(0, np.pi / 2, stop - onset))
    outgoing = round(event.get('restrike_crossfade_s', 0) * RATE)
    if outgoing:
        onset = min(round((event['end_s'] - event['start_s'] + PREROLL) * RATE), count)
        envelope[onset:] *= np.cos(np.linspace(0, np.pi / 2, count - onset))
    else:
        fade = min(round(event['fade_s'] * RATE), count)
        if fade:
            envelope[count - fade:] *= 10 ** (-2 * np.linspace(0, 1, fade))
    return place, segment * envelope


def generate(out, index, duration, seed, lib, noise, split, profile='sampled'):
    performance_seed = seed + index * 104729
    rng = random.Random(performance_seed)
    allowed = HELD_OUT_PICKS if split in ('validation', 'test') else TRAIN_PICKS
    if profile in ('targeted', 'sparse', 'sparse_dynamic'):
        events, sections = plan_targeted(duration, performance_seed, lib, allowed,
                                         sparse=profile in ('sparse', 'sparse_dynamic'),
                                         dynamic=profile == 'sparse_dynamic')
    else:
        events, sections = plan_sampled(duration, performance_seed, lib, allowed)
    size = round(duration * RATE)
    audio = np.zeros(size)
    components = []
    for event in events:
        sample = lib.by_file[event['sample']]
        place, segment = render_sample_event(event, sample, size)
        if not len(segment):
            continue
        audio[place:place + len(segment)] += segment
        components.append((event, place, segment))
    drive = 0.0 if rng.random() < .3 else rng.uniform(.8, 4.0)
    reference = max(np.max(np.abs(audio)), 1e-9)
    if drive:
        audio = reference * np.tanh(drive * audio / reference) / np.tanh(drive)
    bed_offset = rng.randrange(len(noise))
    bed = np.take(noise, np.arange(bed_offset, bed_offset + size), mode='wrap')
    gain = rng.uniform(.25, .75) / max(np.max(np.abs(audio)), 1e-12)
    audio *= gain
    noise_floor_dbfs = rng.uniform(-85, -66)
    audio += bed * 10 ** (noise_floor_dbfs / 20)
    stem = f'{profile}_{index:05d}'
    wav_path = out / f'{stem}.wav'
    sf.write(wav_path, audio, RATE, subtype='PCM_24')
    write_csv(out / f'{stem}.notes.csv', events,
              ['string', 'fret', 'midi', 'start_s', 'end_s', 'technique', 'sample', 'gain_db', 'release_style', 'fade_s',
               'picks_s'] + (['direction', 'audio_end_s', 'restrike_crossfade_s', 'blend_in_s']
                             if profile in ('targeted', 'sparse', 'sparse_dynamic') else []))
    frames = len(audio) // HOP
    times = (np.arange(1, frames + 1) * HOP - 1) / RATE
    valid = np.ones(frames, dtype=bool)
    threshold = 10 ** ((noise_floor_dbfs + 10) / 20)
    for event, place, segment in components:
        padded = np.zeros(size)
        padded[place:place + len(segment)] = segment
        rms = np.sqrt(np.mean(padded[:frames * HOP].reshape(-1, HOP) ** 2, axis=1)) * gain
        active = (times >= event['start_s'] + .1) & (times < event['end_s'])
        valid[active & (rms < threshold)] = False
    edges = np.diff(np.r_[False, valid, False].astype(int))
    timeline = []
    for number, end in enumerate(range(HOP, len(audio) + 1, HOP)):
        time = (end - 1) / RATE
        notes = active_notes(events, time)
        onsets = [e['midi'] for e in events if (end - HOP) / RATE <= e['start_s'] < end / RATE]
        timeline.append({'time_s': end / RATE, 'midi_notes': ' '.join(map(str, notes)),
                         'pitch_classes': ' '.join(NOTE_NAMES[pc] for pc in sorted({n % 12 for n in notes})),
                         'onsets_midi': ' '.join(map(str, onsets)), 'train_valid': int(valid[number])})
    write_csv(out / f'{stem}.frames.csv', timeline,
              ['time_s', 'midi_notes', 'pitch_classes', 'onsets_midi', 'train_valid'])
    metadata = {
        'seed': performance_seed, 'sample_rate': RATE, 'duration_s': duration, 'profile': profile, 'split': split,
        'allowed_pick_indices': sorted(allowed), 'soft_clip_drive': drive,
        'noise_floor_dbfs': noise_floor_dbfs, 'events': events, 'sections': sections,
        'valid_intervals': [[a * HOP / RATE, b * HOP / RATE]
                            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))],
        'label_semantics': 'Event active from the pick to end_s. Re-strikes use an equal-power crossfade starting '
                   'at the next pick, with audio_end_s beyond the logical end_s; ordinary releases fade '
                   'by 40 dB over fade_s. A note cannot outlast its source recording.',
        'confidence_mask': 'Exclude frames 100 ms after a pick where any active note component is <10 dB over the noise bed.'}
    (out / f'{stem}.json').write_text(json.dumps(metadata, indent=2) + '\n')
    guide = [f'# {stem}', '', f'Split: {split}; soft clip drive: {drive:.2f}; noise floor {noise_floor_dbfs:.1f} dBFS.', '',
             'String numbering is low-to-high: 1=E2, 6=E4. MIDI C4=60.', '',
             '| Start (s) | End (s) | Scene | Set | Frets, low to high |', '|---:|---:|---|---|---|']
    for section in sections:
        guide.append(f"| {section['start_s']:.2f} | {section['end_s']:.2f} | {section['technique']} | "
                     f"{section['label']} | {section['frets_low_to_high']} |")
    if profile not in ('targeted', 'sparse', 'sparse_dynamic'):
        (out / f'{stem}.md').write_text('\n'.join(guide) + '\n')
    else:
        write_csv(out / f'{stem}.sections.csv', sections,
                  ['start_s', 'end_s', 'technique', 'category', 'label', 'frets_low_to_high']
                  + (['string_count'] if profile in ('sparse', 'sparse_dynamic') else []))
    return {'id': stem, 'split': split, 'wav': wav_path.name, 'annotation': f'{stem}.json',
            'wav_sha256': hashlib.sha256(wav_path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('captures/sampled_preview_20261023'))
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--duration', type=float, default=48)
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--profile', choices=['sampled', 'targeted', 'sparse', 'sparse_dynamic'], default='sampled')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--long-dir', type=Path, default=Path('recordings/realchords/pickup_long_notes'))
    parser.add_argument('--short-dir', type=Path, default=Path('recordings/realchords/pickup_notes'))
    parser.add_argument('--noise-file', type=Path, default=Path('recordings/realchords/pickup/noise.mp3'))
    parser.add_argument('--append-to', type=Path, help='reference all entries and splits of an existing manifest')
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('output directory must be empty; choose a new directory to preserve prior runs')
    lib = Library(args.long_dir, args.short_dir)
    noise_audio, noise_rate = sf.read(args.noise_file, always_2d=True)
    noise = resample_poly(noise_audio.mean(axis=1), 1, noise_rate // RATE)
    # noise.mp3 also holds handling thumps; keep only its quiet idle blocks as a stationary noise floor.
    block = RATE // 2
    blocks = noise[:len(noise) // block * block].reshape(-1, block)
    quiet = blocks[np.sqrt(np.mean(blocks ** 2, axis=1)) < 10 ** (-70 / 20)]
    if len(quiet) < 10:
        raise ValueError('Not enough quiet idle noise in the noise recording')
    noise = quiet.reshape(-1)
    noise = noise / np.sqrt(np.mean(noise ** 2))
    base_rows = []
    if args.append_to:
        for row in csv.DictReader((args.append_to / 'performances.csv').open()):
            row['wav'] = str((args.append_to / row['wav']).resolve())
            row['annotation'] = str((args.append_to / row['annotation']).resolve())
            if hashlib.sha256(Path(row['wav']).read_bytes()).hexdigest() != row['wav_sha256']:
                raise ValueError(f'Base audio hash mismatch: {row["id"]}')
            row['domain'] = row.get('domain') or 'synthetic'
            base_rows.append(row)
        if {row['id'] for row in base_rows} & {f'{args.profile}_{i:05d}' for i in range(args.count)}:
            parser.error('New performance IDs collide with the base dataset')
    order = list(range(args.count))
    random.Random(args.seed + 1).shuffle(order)
    held = max(1, round(args.count * .1)) if args.count >= 3 else 0
    split_of = {i: 'train' for i in order}
    for i in order[:held]:
        split_of[i] = 'test'
    for i in order[held:2 * held]:
        split_of[i] = 'validation'
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda i: generate(args.out, i, args.duration, args.seed, lib, noise, split_of[i], args.profile),
                            range(args.count)):
            rows.append(row)
            print(f"Generated {len(rows)}/{args.count}: {row['wav']}", flush=True)
    fields = ['id', 'split', 'wav', 'annotation', 'wav_sha256']
    write_csv(args.out / 'addon_performances.csv', rows, fields)
    if base_rows:
        new_rows = [{**row, 'wav': str((args.out / row['wav']).resolve()),
                     'annotation': str((args.out / row['annotation']).resolve()), 'domain': 'sampled'} for row in rows]
        write_csv(args.out / 'performances.csv', base_rows + new_rows, fields + ['domain'])
    else:
        write_csv(args.out / 'performances.csv', [{**row, 'domain': 'sampled'} for row in rows], fields + ['domain'])
    (args.out / 'generation.json').write_text(json.dumps({
        'seed': args.seed, 'count': args.count, 'profile': args.profile, 'duration_s': args.duration,
        'base_manifest': str(args.append_to.resolve()) if args.append_to else None, 'base_count': len(base_rows),
        'base_manifest_sha256': (hashlib.sha256((args.append_to / 'performances.csv').read_bytes()).hexdigest()
                                 if args.append_to else None),
        'library_manifests': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in lib.manifests},
        'noise_file': str(args.noise_file),
        'note': 'Validation/test performances use only pick_index 2 of the long samples; the short notes (frets 12-22) '
                'and repeat-pick clips are shared with training, so internal splits overstate generalization.'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
