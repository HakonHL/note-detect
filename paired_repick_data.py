"""Paired clean mixtures: intact natural re-picks versus sustain-based reconstructions."""

import csv
import hashlib
from collections import defaultdict

import numpy as np

from compare_clean_data import BASE, OPEN, read_audio, level_match, example, isolated_examples
from preview_paired_repicks import assemble_lane
from event_midi_prototype import RATE, groups_from_events
from source_attack_timing import load_attack_times, resolve_attack_times, align_sustain


def source_splits(keys, notes, rng):
    mapping = {key: 'train' for key in keys}
    by_pitch = defaultdict(list)
    for key in keys:
        by_pitch[notes[key]].append(key)
    held = {'validation': 0, 'test': 0}
    for pitch in rng.permutation(sorted(by_pitch)):
        choices = list(by_pitch[pitch])
        rng.shuffle(choices)
        for key in choices[1:]:
            split = min(held, key=held.get)
            if held[split] >= 8:
                continue
            mapping[key] = split
            held[split] += 1
    return mapping


def paired_examples(rng, scenes_per_split=36, attack_times=None):
    root = BASE / 'pickup_long_notes'
    repicks = {(int(row['string']), int(row['fret'])): row
               for row in csv.DictReader((root / 'repick_clips.csv').open())}
    sustains = defaultdict(list)
    for row in csv.DictReader((root / 'notes_full.csv').open()):
        sustains[(int(row['string']), int(row['fret']))].append(row)
    picks = defaultdict(list)
    for row in csv.DictReader((root / 'repick_picks.csv').open()):
        picks[row['file']].append(float(row['time_in_clip_s']))
    annotations = load_attack_times(attack_times) if attack_times is not None else None
    aligned_onsets = {}
    selected, audit = {}, []
    for key, row in repicks.items():
        choices = sustains[key]
        if annotations is not None:
            try:
                picks[row['file']] = resolve_attack_times(root, row['file'], picks[row['file']], annotations)
                verified_sources = []
                for item in choices:
                    try:
                        onset = resolve_attack_times(root, item['file'], [.01], annotations)[0]
                    except ValueError:
                        continue
                    aligned_onsets[item['file']] = onset
                    verified_sources.append(item)
                if not verified_sources:
                    raise ValueError('No verified sustained source attack')
                choices = verified_sources
            except ValueError as error:
                audit.append({'string': key[0], 'fret': key[1], 'midi': int(row['midi']),
                              'natural': str(root / row['file']), 'eligible': False, 'reason': str(error)})
                continue
        source = max(choices, key=lambda item: float(item['length_s']) - aligned_onsets.get(item['file'], .01) + .01)
        needed = max(np.diff(picks[row['file']] + [float(row['length_s'])])) + .04
        available = float(source['length_s']) - aligned_onsets.get(source['file'], .01) + .01
        eligible = bool(available >= needed)
        audit.append({'string': key[0], 'fret': key[1], 'midi': int(row['midi']),
                      'natural': str(root / row['file']), 'sustained': str(root / source['file']),
                      'natural_sha256': hashlib.sha256((root / row['file']).read_bytes()).hexdigest(),
                      'sustained_sha256': hashlib.sha256((root / source['file']).read_bytes()).hexdigest(),
                      'required_s': float(needed), 'available_s': available, 'eligible': eligible})
        if eligible:
            selected[key] = (row, source)
    if not selected:
        raise ValueError('No verified source clips available; audit source attacks before generating training data')
    mapping = source_splits(list(selected), {key: int(rows[0]['midi']) for key, rows in selected.items()}, rng)
    for row in audit:
        row['split'] = mapping.get((row['string'], row['fret']), 'excluded')
    cached = {key: (level_match(read_audio(root / native['file'])),
                    level_match(align_sustain(read_audio(root / sustain['file']),
                                             aligned_onsets.get(sustain['file'], .01))))
              for key, (native, sustain) in selected.items()}
    natural_examples, sustained_examples = [], []
    for split in ('train', 'validation', 'test'):
        pool = [key for key in selected if mapping[key] == split]
        strings = sorted({key[0] for key in pool})
        if not pool:
            raise ValueError('Insufficient source-disjoint clips for a complete comparison')
        for scene in range(max(scenes_per_split, len(pool))):
            anchor = pool[scene % len(pool)]
            count = min(int(rng.choice([1, 2, 3, 4, 5, 6], p=[.3, .3, .25, .1, .025, .025])), len(strings))
            voicing = [anchor]
            other_strings = [string for string in strings if string != anchor[0]]
            rng.shuffle(other_strings)
            for string in other_strings[:count - 1]:
                candidates = [key for key in pool if key[0] == string and abs(key[1] - anchor[1]) <= 4]
                if not candidates:
                    continue
                voicing.append(candidates[int(rng.integers(len(candidates)))])
            shifts = [.5 + (rng.uniform(.15, .4) * index if scene % 3 == 0 else 0)
                      for index in range(len(voicing))]
            end = min(shift + float(selected[key][0]['length_s']) - .01 for key, shift in zip(voicing, shifts))
            size = round((end + .3) * RATE)
            native_mix, sustain_mix = np.zeros(size), np.zeros(size)
            events, native_sources, sustain_sources = [], [], []
            for key, shift in zip(voicing, shifts):
                native, sustain = selected[key]
                native_audio, sustain_audio = cached[key]
                times = [shift + time - .01 for time in picks[native['file']] if shift + time - .01 < end - .08]
                if not times:
                    continue
                place = round((shift - .01) * RATE)
                length = min(round((end - shift + .01) * RATE), len(native_audio))
                component = native_audio[:length].astype(float).copy()
                fade = min(round(.12 * RATE), length)
                component[-fade:] *= 10 ** (-2 * np.linspace(0, 1, fade))
                gain = 10 ** (rng.uniform(-6, 0) / 20)
                native_mix[place:place + length] += component * gain
                rebuilt, _ = assemble_lane(sustain_audio, times, end)
                sustain_mix[:len(rebuilt)] += rebuilt * gain
                midi = int(native['midi'])
                events.extend({'start_s': time, 'end_s': end, 'midi': midi} for time in times)
                native_sources.append(str(root / native['file']))
                sustain_sources.append(str(root / sustain['file']))
            gain = .6 / max(float(abs(native_mix).max()), float(abs(sustain_mix).max()), 1e-9)
            native_mix = (native_mix * gain).astype(np.float32)
            sustain_mix = (sustain_mix * gain).astype(np.float32)
            for index, (time, pitches) in enumerate(groups_from_events(events)):
                if time + .096 > end:
                    continue
                identity = f'{split}:scene{scene}:attack{index}'
                for target, audio, sources in [(natural_examples, native_mix, native_sources),
                                                (sustained_examples, sustain_mix, sustain_sources)]:
                    target.append(example(audio, time, sorted(pitches), identity, ' + '.join(sources), split,
                                          source_files=sources, paired_id=identity, string_count=len(voicing),
                                          shared_mix_gain=gain))
    isolated = isolated_examples()
    for item in isolated:
        item['split'] = mapping.get((item['string'], item['fret']), 'train')
    return {'natural_repicks': natural_examples, 'sustained_reconstruction': sustained_examples}, isolated, audit