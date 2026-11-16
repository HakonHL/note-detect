#!/usr/bin/env python3
"""Matched clean mixtures from natural re-picks versus reconstructed sustain attacks."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from compare_clean_data import read_audio, level_match, OPEN
from gen_sampled_performances import render_sample_event, PREROLL
from event_midi_prototype import RATE

ROOT = Path('recordings/realchords/pickup_long_notes')


def assemble_lane(sustain, picks, duration):
    audio = np.zeros(round(duration * RATE))
    events = []
    for number, onset in enumerate(picks):
        next_onset = picks[number + 1] if number + 1 < len(picks) else None
        end = next_onset if next_onset is not None else duration
        event = {'start_s': onset, 'end_s': end, 'gain_db': 0., 'fade_s': .12}
        if next_onset is not None:
            overlap = min(.025, duration - next_onset)
            event['audio_end_s'] = next_onset + overlap
            event['restrike_crossfade_s'] = overlap
        if number:
            event['blend_in_s'] = min(.025, duration - onset)
        from types import SimpleNamespace
        place, segment = render_sample_event(event, SimpleNamespace(audio=sustain), len(audio))
        if len(segment):
            audio[place:place + len(segment)] += segment
        events.append(event)
    return audio, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('captures/paired_repick_preview_20261026'))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose an empty output directory to preserve previews')
    repicks = {(int(row['string']), int(row['fret'])): row
               for row in csv.DictReader((ROOT / 'repick_clips.csv').open())}
    sustain_rows = defaultdict(list)
    for row in csv.DictReader((ROOT / 'notes_full.csv').open()):
        sustain_rows[(int(row['string']), int(row['fret']))].append(row)
    pick_times = defaultdict(list)
    for row in csv.DictReader((ROOT / 'repick_picks.csv').open()):
        pick_times[row['file']].append(float(row['time_in_clip_s']))

    def suitable(voicing):
        for key in voicing:
            row = repicks[key]
            times = pick_times[row['file']]
            needed = max(np.diff(times + [float(row['length_s'])])) + .04
            if max(float(source['length_s']) for source in sustain_rows[key]) < needed:
                return False
        return True

    candidates = [
        ('01_single_low_E', [[(1, 0)]]),
        ('02_two_string_E_power', [[(1, 0), (2, 2)]]),
        ('03_three_string_chord', [[(1, 0), (2, 2), (4, 1)], [(2, 0), (3, 2), (5, 1)],
                                    [(1, 3), (3, 0), (5, 0)]]),
        ('04_four_string_Dm7', [[(2, 0), (3, 0), (4, 5), (5, 6)]])]
    selected = []
    for name, choices in candidates:
        usable = next((voicing for voicing in choices if suitable(voicing)), None)
        if usable is None:
            raise ValueError(f'No fully covered source schedule for {name}; do not extrapolate tails')
        selected.append((name, usable))
    args.out.mkdir(parents=True)
    paired_rows = []
    for name, voicing in selected:
        shifts = [.5 + (.35 * index if name.startswith('04') else 0) for index in range(len(voicing))]
        usable_lengths = [float(repicks[key]['length_s']) - PREROLL for key in voicing]
        scene_end = min(shift + length for shift, length in zip(shifts, usable_lengths))
        duration = scene_end + .4
        natural = np.zeros(round(duration * RATE))
        rebuilt = np.zeros_like(natural)
        metadata = {'name': name, 'duration_s': duration, 'clean_only': True,
                    'post_mix_gain_shared': True, 'voices': [], 'onsets': [],
                    'note': 'Independent natural pick timings are retained, not time-stretched. '
                            'Sustain reconstruction follows the same schedule; no loops or modeled tails.'}
        for index, (key, shift) in enumerate(zip(voicing, shifts)):
            row = repicks[key]
            source = max(sustain_rows[key], key=lambda item: float(item['length_s']))
            native_audio = level_match(read_audio(ROOT / row['file']))
            sustain_audio = level_match(read_audio(ROOT / source['file']))
            times = [shift + time - PREROLL for time in pick_times[row['file']]
                     if shift + time - PREROLL < scene_end - .08]
            lane_duration = scene_end - shift + PREROLL
            required = [times[position + 1] - time + .04 for position, time in enumerate(times[:-1])]
            required.append(scene_end - times[-1] + PREROLL)
            if max(required) > len(sustain_audio) / RATE:
                raise ValueError('Sustain source is too short; refusing a mismatched pair')
            prefix_place = round((shift - PREROLL) * RATE)
            count = min(round(lane_duration * RATE), len(native_audio))
            lane = native_audio[:count].astype(float).copy()
            attack = min(round(.003 * RATE), count)
            lane[:attack] *= np.linspace(0, 1, attack)
            fade = min(round(.12 * RATE), count)
            lane[-fade:] *= 10 ** (-2 * np.linspace(0, 1, fade))
            gain = 10 ** ((-2 * index) / 20)
            natural[prefix_place:prefix_place + len(lane)] += lane * gain
            rebuilt_lane, rendered_events = assemble_lane(sustain_audio, times, scene_end)
            rebuilt[:len(rebuilt_lane)] += rebuilt_lane * gain
            midi = OPEN[key[0] - 1] + key[1]
            metadata['voices'].append({'string': key[0], 'fret': key[1], 'midi': midi,
                'natural_source': str(ROOT / row['file']), 'sustain_source': str(ROOT / source['file']),
                'natural_sha256': hashlib.sha256((ROOT / row['file']).read_bytes()).hexdigest(),
                'sustain_sha256': hashlib.sha256((ROOT / source['file']).read_bytes()).hexdigest(),
                'gain_db': -2 * index, 'pick_times_s': times, 'reconstructed_events': rendered_events})
            metadata['onsets'].extend({'time_s': time, 'string': key[0], 'fret': key[1], 'midi': midi}
                                      for time in times)
        gain = .65 / max(float(np.max(np.abs(natural))), float(np.max(np.abs(rebuilt))), 1e-9)
        natural *= gain
        rebuilt *= gain
        metadata['shared_gain'] = gain
        metadata['onsets'].sort(key=lambda row: (row['time_s'], row['string']))
        sf.write(args.out / f'{name}_natural.wav', natural, RATE, subtype='PCM_24')
        sf.write(args.out / f'{name}_sustained.wav', rebuilt, RATE, subtype='PCM_24')
        (args.out / f'{name}.json').write_text(json.dumps(metadata, indent=2))
        with (args.out / f'{name}.onsets.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['time_s', 'string', 'fret', 'midi'])
            writer.writeheader(); writer.writerows(metadata['onsets'])
        paired_rows.append({'name': name, 'strings': len(voicing), 'duration_s': duration,
                            'onsets': len(metadata['onsets'])})
        print(name, 'strings', len(voicing), 'seconds', round(duration, 2), 'onsets', len(metadata['onsets']), flush=True)
    (args.out / 'pairs.json').write_text(json.dumps(paired_rows, indent=2))


if __name__ == '__main__':
    main()