#!/usr/bin/env python3
"""Generate dry continuous guitar performances and sample-aligned event labels."""

import argparse
import csv
import hashlib
import json
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from gen_chords import GUITAR_PROGRAMS, OPEN_STRINGS, find_soundfont, render_midi
from gen_notes import NOTE_NAMES, pick_set, sample_voicing
from fft_chroma import RATE, HOP


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def active_notes(events, time):
    return sorted({event['midi'] for event in events if event['start_s'] <= time < event['end_s']})


def targets_at(events, ends):
    targets = np.zeros((len(ends), 12), dtype=np.float32)
    for index, end in enumerate(ends):
        time = (int(end) - 1) / RATE
        for event in events:
            if event['start_s'] <= time < event['end_s']:
                pcs = event.get('pitch_classes')
                if pcs is None:
                    pcs = [event['midi'] % 12]
                targets[index, pcs] = 1
    return targets


def plan(duration, seed):
    rng = random.Random(seed)
    events, sections = [], []
    modes = ['repeated', 'strum', 'arpeggio', 'overlap', 'partial_release', 'rest', 'single', 'strum']
    categories = ['single', 'power', 'triad', 'interval', 'tetrad', 'none', 'single', 'random']
    block_start = .6
    block_index = 0
    while block_start < duration - 1:
        mode = modes[block_index % len(modes)]
        category = categories[block_index % len(categories)]
        block_end = min(block_start + 3.15, duration - .6)
        if mode == 'rest':
            label, frets = 'quiet rest', [None] * 6
        else:
            for _ in range(100):
                label, pcs, lo, hi, low = pick_set(category, rng)
                voicing = sample_voicing(pcs, lo, hi, rng, max_fret=22, low_strings=low)
                if voicing is not None:
                    break
            else:
                raise RuntimeError('Could not sample playable voicing')
            frets, _ = voicing
            strings = [string for string, fret in enumerate(frets) if fret is not None]
            if rng.random() < .5:
                strings.reverse()
            repeats = rng.randint(4, 7) if mode == 'repeated' else (2 if mode == 'strum' else 1)
            spacing = .17 if mode == 'arpeggio' else (.26 if mode == 'overlap' else rng.uniform(.008, .035))
            for repeat in range(repeats):
                repeat_start = block_start + repeat * (block_end - block_start - .3) / repeats
                for order, string in enumerate(strings):
                    start = repeat_start + order * spacing + rng.uniform(0, .003)
                    hold = rng.uniform(.35, 1.7)
                    if mode == 'repeated':
                        hold = .8
                    if mode in ('strum', 'arpeggio', 'overlap') and repeat == repeats - 1:
                        hold = block_end - start
                    if mode == 'partial_release':
                        hold = .35 + order * .26
                    end = min(start + hold, block_end)
                    if end - start < .08:
                        continue
                    events.append({'string': string + 1, 'fret': frets[string],
                                   'midi': OPEN_STRINGS[string] + frets[string],
                                   'start_s': round(start * RATE) / RATE,
                                   'end_s': round(end * RATE) / RATE,
                                   'velocity': rng.randint(58, 115), 'technique': mode})
        sections.append({'start_s': block_start, 'end_s': block_end, 'technique': mode,
                         'category': category, 'label': label, 'frets_low_to_high': frets})
        block_start += 2.9
        block_index += 1
    for string in range(1, 7):
        notes = sorted([event for event in events if event['string'] == string], key=lambda event: event['start_s'])
        for previous, following in zip(notes, notes[1:]):
            previous['end_s'] = min(previous['end_s'], following['start_s'] - .008)
    events.sort(key=lambda event: (event['start_s'], event['string']))
    return events, sections


SUSTAIN_SCENES = ['hold', 'overlap', 'build_up', 'drone_melody', 'let_ring_arpeggio',
                  'staggered_release', 'repick']
SUSTAIN_WEIGHTS = [.22, .17, .1, .12, .13, .13, .13]


def pick_frets(category, rng):
    if category == 'single':
        string = rng.randrange(6)
        fret = rng.randrange(22)
        frets = [None] * 6
        frets[string] = fret
        return NOTE_NAMES[(OPEN_STRINGS[string] + fret) % 12], frets
    for _ in range(100):
        label, pcs, lo, hi, low = pick_set(category, rng)
        voicing = sample_voicing(pcs, lo, hi, rng, max_fret=22, low_strings=low)
        if voicing is not None:
            return label, voicing[0]
    raise RuntimeError('Could not sample sustained voicing')


def plan_sustained(duration, seed):
    """Long ringing notes in the ways they occur in real playing; ends are gate ends with a fade into them."""
    rng = random.Random(seed)
    limit = duration - .6
    events, sections = [], []

    def add(scene, string, fret, start, end, style, velocity=None):
        start, end = round(start * RATE) / RATE, round(min(end, limit) * RATE) / RATE
        if end - start < .3:
            return None
        midi = OPEN_STRINGS[string] + fret
        # FluidR3 low notes plateau for seconds; high notes already decay fast natively.
        tau = rng.uniform(2.5, 5) if midi < 52 else rng.uniform(4, 8) if midi < 64 else rng.uniform(8, 16)
        release = rng.uniform(2, 4) if style == 'ring' else rng.uniform(.15, .35)
        event = {'string': string + 1, 'fret': fret, 'midi': midi, 'start_s': start, 'end_s': end,
                 'velocity': velocity or rng.randint(60, 115), 'technique': scene,
                 'decay_tau_s': tau, 'release_style': style,
                 'release_s': min(release, .6 * (end - start))}
        events.append(event)
        return event

    def chord(scene, frets, start, end, style, order=None, spread=None, stagger=None):
        strings = order or [s for s, fret in enumerate(frets) if fret is not None]
        strum = rng.uniform(.008, .035) if spread is None else spread
        for index, string in enumerate(strings):
            note_end = end - (rng.uniform(0, .4 if style == 'ring' else .05) if stagger is None else stagger[index])
            add(scene, string, frets[string], start + index * strum, note_end, style)

    def style_pick(p_ring=.75):
        return 'ring' if rng.random() < p_ring else 'mute'

    def category_pick(multi=True):
        if multi:
            return rng.choices(['power', 'triad', 'tetrad', 'random'], weights=[.15, .4, .3, .15])[0]
        return rng.choices(['single', 'power', 'triad', 'tetrad', 'random'],
                           weights=[.45, .1, .2, .15, .1])[0]

    start = .6
    while start + 3 < limit:
        scene = rng.choices(SUSTAIN_SCENES, weights=SUSTAIN_WEIGHTS)[0]
        category = category_pick(multi=scene not in ('hold', 'repick'))
        label, frets = pick_frets(category, rng)
        strings = [s for s, fret in enumerate(frets) if fret is not None]
        before = len(events)
        if scene == 'hold':
            style = style_pick()
            end = start + (rng.uniform(6, 14) if style == 'ring' else rng.uniform(2, 8))
            order = strings[::-1] if rng.random() < .5 else strings
            chord(scene, frets, start, end, style, order=order)
        elif scene == 'overlap':
            # Second chord struck while the first still rings; first keeps going on untouched strings.
            gap = rng.uniform(1.5, 5)
            label2, frets2 = pick_frets(category_pick(), rng)
            label = f'{label} > {label2}'
            style = style_pick()
            chord(scene, frets, start, start + gap + rng.uniform(1, 5), style)
            end2 = start + gap + (rng.uniform(4, 10) if style_pick() == 'ring' else rng.uniform(2, 5))
            chord(scene, frets2, start + gap, end2, style_pick())
        elif scene == 'build_up':
            order = strings if rng.random() < .6 else rng.sample(strings, len(strings))
            time_at = start
            end = start + len(order) * 1.6 + rng.uniform(3, 7)
            style = style_pick()
            for string in order:
                add(scene, string, frets[string], time_at, end - rng.uniform(0, .4 if style == 'ring' else .05), style)
                time_at += rng.uniform(.6, 2.2)
        elif scene == 'drone_melody':
            drone = rng.randrange(3)
            drone_fret = rng.randrange(13)
            hold = rng.uniform(6, 12)
            add(scene, drone, drone_fret, start, start + hold, 'ring')
            label = NOTE_NAMES[(OPEN_STRINGS[drone] + drone_fret) % 12] + ' drone + melody'
            for _ in range(rng.randint(2, 5)):
                string = rng.randrange(drone + 1, 6)
                at = start + rng.uniform(.8, hold - 1.2)
                add(scene, string, rng.randrange(16), at, at + rng.uniform(.4, 2.2),
                    style_pick(.4), rng.randint(70, 120))
            end = start + hold
        elif scene == 'let_ring_arpeggio':
            order = strings if rng.random() < .5 else strings[::-1]
            spacing = rng.uniform(.2, .55)
            end = start + len(order) * spacing + rng.uniform(3, 9)
            chord(scene, frets, start, end, style_pick(.85), order=order, spread=spacing)
        elif scene == 'staggered_release':
            order = rng.sample(strings, len(strings))
            base = rng.uniform(2, 4)
            stagger_times = sorted(rng.uniform(0, 1.5 * len(order)) for _ in order)
            end = start + base + stagger_times[-1]
            chord(scene, frets, start, end, 'mute', stagger=[end - (start + base + t) for t in stagger_times])
            for event in events[before:]:
                if rng.random() < .4:
                    event['release_style'] = 'ring'
                    event['release_s'] = min(rng.uniform(2, 4), .6 * (event['end_s'] - event['start_s']))
        else:
            # Same chord re-struck while the previous strike still rings.
            time_at = start
            for _ in range(rng.randint(2, 4)):
                chord(scene, frets, time_at, limit, 'ring', stagger=[0] * 6)
                time_at += rng.uniform(1.5, 3.5)
            end = min(limit, time_at + rng.uniform(3, 8))
            for event in events[before:]:
                event['end_s'] = round(end * RATE) / RATE
                event['release_s'] = min(event['release_s'], .6 * (end - event['start_s']))
        scene_events = events[before:]
        if not scene_events:
            start += 1
            continue
        end = max(event['end_s'] for event in scene_events)
        sections.append({'start_s': start, 'end_s': end, 'technique': scene, 'category': category,
                         'label': label, 'frets_low_to_high': frets})
        next_start = end + rng.uniform(.35, .9)
        if rng.random() < .25:
            next_start = max(start + 3, end - rng.uniform(1.5, 4))
        start = next_start
    # A re-struck string is damped by the new pick, not faded over seconds.
    for string in range(1, 7):
        notes = sorted([e for e in events if e['string'] == string], key=lambda e: e['start_s'])
        for previous, following in zip(notes, notes[1:]):
            if previous['end_s'] > following['start_s'] - .008:
                previous['end_s'] = round((following['start_s'] - .008) * RATE) / RATE
                previous['release_style'] = 'mute'
                previous['release_s'] = min(.12, .6 * (previous['end_s'] - previous['start_s']))
    events[:] = [e for e in events if e['end_s'] - e['start_s'] >= .1]
    events.sort(key=lambda event: (event['start_s'], event['string']))
    return events, sections


def generate(out, index, duration, seed, sf2, profile='mixed'):
    performance_seed = seed + index * 104729
    rng = random.Random(performance_seed)
    events, sections = (plan_sustained if profile == 'sustained' else plan)(duration, performance_seed)
    tone = rng.choices(['clean', 'jazz', 'muted'], weights=[.8, .15, .05])[0]
    if profile == 'sustained':
        tone = rng.choices(['clean', 'jazz'], weights=[.85, .15])[0]
    drive = 1.4 if index % 5 == 4 else 0.0
    if profile == 'sustained':
        # Drive is relative to the performance peak: 0 clean, ~1 light crunch, 4 firm but not fuzz.
        drive = 0.0 if rng.random() < .3 else rng.uniform(.8, 4.0)
    if drive:
        tone = 'clean'
    cents = rng.uniform(-10, 10)
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)
    audio = np.zeros(round(duration * RATE), dtype=np.float64)
    components = {}
    for string in range(1, 7):
        instrument = pretty_midi.Instrument(program=GUITAR_PROGRAMS[tone], name=f'String {string} low-to-high')
        instrument.pitch_bends.append(pretty_midi.PitchBend(round(cents / 200 * 8192), time=0))
        string_events = [event for event in events if event['string'] == string]
        if not string_events:
            continue
        for event in string_events:
            instrument.notes.append(pretty_midi.Note(event['velocity'], event['midi'], event['start_s'], event['end_s']))
        midi.instruments.append(instrument)
        single = pretty_midi.PrettyMIDI(initial_tempo=120)
        single.instruments.append(instrument)
        with tempfile.TemporaryDirectory() as temp:
            rendered, sr = render_midi(single, sf2, RATE, .35, temp)
        if sr != RATE:
            raise ValueError('Renderer sample rate mismatch')
        rendered = np.pad(rendered, (0, max(0, len(audio) - len(rendered))))[:len(audio)]
        envelope = np.zeros(len(audio))
        for event in string_events:
            start, end = round(event['start_s'] * RATE), round(event['end_s'] * RATE)
            envelope[start:end] = 1
            attack = min(round(.002 * RATE), end - start)
            envelope[start:start+attack] *= np.linspace(0, 1, attack)
            if profile == 'sustained':
                envelope[start:end] *= np.exp(-np.arange(end-start) / (RATE*event['decay_tau_s']))
                release = min(round(event['release_s'] * RATE), end - start)
                shape = np.linspace(0, 1, release) ** (2 if event['release_style'] == 'ring' else 1)
                envelope[end-release:end] *= 10 ** (-3 * shape)
            else:
                release = min(round(.015 * RATE), end - start)
                envelope[end-release:end] *= np.linspace(1, 0, release)
        component = rendered * envelope
        audio += component
        if profile == 'sustained':
            components[string] = component
    noise_rng = np.random.default_rng(performance_seed)
    if drive and profile == 'sustained':
        reference = np.max(np.abs(audio))
        audio = reference * np.tanh(drive * audio / reference) / np.tanh(drive)
    elif drive:
        audio = .22 * np.tanh(drive * audio / .22) / drive
    peak = np.max(np.abs(audio))
    peak_target = rng.uniform(.25, .75)
    gain = peak_target / max(peak, 1e-12)
    audio *= gain
    noise_floor_dbfs = rng.uniform(-90, -75) if profile == 'sustained' else rng.uniform(-85, -65)
    audio += noise_rng.standard_normal(len(audio)) * 10 ** (noise_floor_dbfs / 20)
    stem = f'sustain_{index:05d}' if profile == 'sustained' else f'performance_{index:05d}'
    wav_path = out / f'{stem}.wav'
    sf.write(wav_path, audio, RATE, subtype='PCM_24')
    midi.write(str(out / f'{stem}.mid'))
    note_fields = ['string', 'fret', 'midi', 'start_s', 'end_s', 'velocity', 'technique']
    if profile == 'sustained':
        note_fields += ['decay_tau_s', 'release_style', 'release_s']
    write_csv(out / f'{stem}.notes.csv', events, note_fields)
    timeline = []
    for end in range(HOP, len(audio) + 1, HOP):
        notes = active_notes(events, (end - 1) / RATE)
        onsets = [event['midi'] for event in events if (end - HOP) / RATE <= event['start_s'] < end / RATE]
        timeline.append({'time_s': end / RATE, 'midi_notes': ' '.join(map(str, notes)),
                         'pitch_classes': ' '.join(NOTE_NAMES[pc] for pc in sorted({note % 12 for note in notes})),
                         'onsets_midi': ' '.join(map(str, onsets))})
    write_csv(out / f'{stem}.frames.csv', timeline, ['time_s', 'midi_notes', 'pitch_classes', 'onsets_midi'])
    metadata = {'seed': performance_seed, 'sample_rate': RATE, 'duration_s': duration,
                'tone': tone, 'soft_clip_drive': drive, 'tuning_cents': cents,
                'noise_floor_dbfs': noise_floor_dbfs, 'events': events, 'sections': sections,
                'label_semantics': 'MIDI gate active at last sample of each trailing window; per-string audio gated to note ends, ' +
                    ('extra exponential decay plus 60 dB release ending at gate end (ring: 2-4 s accelerating fade; mute: 150-350 ms).'
                     if profile == 'sustained' else '15 ms fade before end.') + ' Not perceptual audibility labels.'}
    if profile == 'sustained':
        valid = np.ones(len(audio)//HOP, dtype=bool)
        for string, component in components.items():
            usable = component[:len(valid)*HOP].reshape(-1, HOP)
            rms = np.sqrt(np.mean(usable**2, axis=1)) * gain
            times = (np.arange(1, len(valid)+1)*HOP-1)/RATE
            for event in events:
                if event['string'] == string:
                    active = (times >= event['start_s']+.1) & (times < event['end_s'])
                    valid[active & (rms < 10**((noise_floor_dbfs+10)/20))] = False
        edges = np.diff(np.r_[False, valid, False].astype(int))
        metadata['valid_intervals'] = [[start*HOP/RATE, end*HOP/RATE]
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
        metadata['profile'] = profile
        metadata['confidence_mask'] = 'Exclude sustained gates after 100 ms if any active string has <10 dB clean-component RMS over the pre-saturation background floor; 20 ms blocks. Gate labels retained for inspection.'
        for frame, confident in zip(timeline, valid):
            frame['train_valid'] = int(confident)
        write_csv(out / f'{stem}.frames.csv', timeline,
                  ['time_s', 'midi_notes', 'pitch_classes', 'onsets_midi', 'train_valid'])
    (out / f'{stem}.json').write_text(json.dumps(metadata, indent=2) + '\n')
    guide = [f'# {stem}', '', f'Tone: {tone}; soft clip drive: {drive}; tuning: {cents:+.1f} cents.', '',
             'String numbering is low-to-high: 1=E2, 6=E4. MIDI C4=60.', '',
             '| Start (s) | End (s) | Technique | Intended set | Frets, low to high |',
             '|---:|---:|---|---|---|']
    for section in sections:
        guide.append(f"| {section['start_s']:.2f} | {section['end_s']:.2f} | {section['technique']} | {section['label']} | {section['frets_low_to_high']} |")
    (out / f'{stem}.md').write_text('\n'.join(guide) + '\n')
    return {'id': stem, 'split': 'train', 'wav': wav_path.name, 'annotation': f'{stem}.json',
            'wav_sha256': hashlib.sha256(wav_path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('captures/sequence_preview'))
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--duration', type=float, default=24)
    parser.add_argument('--seed', type=int, default=20261022)
    parser.add_argument('--sf2')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--profile', choices=['mixed', 'sustained'], default='mixed')
    parser.add_argument('--append-to', type=Path,
                        help='preserve and reference all entries/splits from an existing dataset manifest')
    args = parser.parse_args()
    if args.count < 1 or args.duration < 12 or args.workers < 1:
        parser.error('count must be positive and duration at least 12 seconds')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('output directory must be empty; choose a new directory to preserve prior runs')
    base_rows = []
    if args.append_to:
        with (args.append_to / 'performances.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                row['wav'] = str((args.append_to / row['wav']).resolve())
                row['annotation'] = str((args.append_to / row['annotation']).resolve())
                if hashlib.sha256(Path(row['wav']).read_bytes()).hexdigest() != row['wav_sha256']:
                    raise ValueError(f'Base audio hash mismatch: {row["id"]}')
                row['domain'] = row.get('domain') or 'synthetic'
                base_rows.append(row)
        prefix = 'sustain' if args.profile == 'sustained' else 'performance'
        if {row['id'] for row in base_rows} & {f'{prefix}_{index:05d}' for index in range(args.count)}:
            parser.error('New performance IDs collide with the base dataset; use a separate profile/dataset')
    args.out.mkdir(parents=True, exist_ok=True)
    sf2 = find_soundfont(args.sf2)
    def render(index):
        return generate(args.out, index, args.duration, args.seed, sf2, args.profile)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(render, range(args.count)):
            rows.append(row)
            print(f"Generated {len(rows)}/{args.count}: {row['wav']}", flush=True)
    if len(rows) >= 3:
        order = list(range(len(rows)))
        random.Random(args.seed + 1).shuffle(order)
        held_count = max(1, round(len(rows) * .1))
        for index in order[:held_count]:
            rows[index]['split'] = 'test'
        for index in order[held_count:2*held_count]:
            rows[index]['split'] = 'validation'
    fields = ['id', 'split', 'wav', 'annotation', 'wav_sha256']
    write_csv(args.out / 'addon_performances.csv', rows, fields)
    if base_rows:
        new_rows = [{**row, 'wav': str((args.out / row['wav']).resolve()),
                     'annotation': str((args.out / row['annotation']).resolve()), 'domain': 'synthetic'} for row in rows]
        combined = base_rows + new_rows
        if len({row['id'] for row in combined}) != len(combined):
            raise ValueError('Duplicate performance IDs; select the sustained profile for an additive dataset')
        write_csv(args.out / 'performances.csv', combined, fields + ['domain'])
    else:
        write_csv(args.out / 'performances.csv', rows, fields)
    (args.out / 'generation.json').write_text(json.dumps({'seed': args.seed, 'count': args.count,
        'profile': args.profile, 'base_manifest': str(args.append_to.resolve()) if args.append_to else None,
        'base_count': len(base_rows),
        'base_manifest_sha256': hashlib.sha256((args.append_to / 'performances.csv').read_bytes()).hexdigest() if args.append_to else None,
        'duration_s': args.duration, 'soundfont': str(sf2),
        'soundfont_sha256': hashlib.sha256(Path(sf2).read_bytes()).hexdigest()}, indent=2) + '\n')


if __name__ == '__main__':
    main()