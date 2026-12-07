#!/usr/bin/env python3
"""Render candidate pitch/onset model pairs on the listening takes (MIDI, guitar-left/MIDI-right WAV, events CSV).

Usage: render_candidates.py --out DIR --onset name=model.keras@threshold ... label=pitch.keras@threshold@onset_name ...
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.signal import resample_poly

import render_riff_midi as rrm
import score_labelled_take as scorer
from evaluate_onset_models import LABELS, SOURCES, candidates, gated
from simulate_device_onsets import frame_scores, load_frontend
from stream_onset_experiments import RATE

TAKES = ('ref', 'ref1', 'testriff6_1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates', nargs='+', help='label=pitch.keras@threshold@onset_name')
    parser.add_argument('--onset', action='append', required=True, help='name=model.keras@threshold')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audio, onsets = {}, {}
    onset_models = {}
    for item in args.onset:
        name, spec = item.split('=', 1)
        path, threshold = spec.split('@')
        onset_models[name] = (tf.keras.models.load_model(path, compile=False), float(threshold), path)
    with tempfile.TemporaryDirectory(prefix='render-frontend-') as temporary:
        library = load_frontend(args.sdk, temporary)
        for take in TAKES:
            mono, rate, _ = rrm.load_source(SOURCES[take])
            pcm = np.clip(np.rint(resample_poly(mono, RATE, rate) * 32768), -32768, 32767).astype(np.int16)
            audio[take] = pcm.astype(np.float32) / 32768
            found = candidates(audio[take], *frame_scores(library, pcm))
            duration = len(pcm) / RATE
            for name, (model, threshold, _) in onset_models.items():
                emitted = gated(found, rrm.onset_probability(model, audio[take], found), threshold)
                onsets[take, name] = np.array([onset for onset, _ in emitted if onset + .192 <= duration])
    summary = {'onsets': {name: {'model': path, 'threshold': threshold} for name, (_, threshold, path) in
                          onset_models.items()}, 'candidates': {}}
    for item in args.candidates:
        label, spec = item.split('=', 1)
        path, threshold, onset_name = spec.split('@')
        model = tf.keras.models.load_model(path, compile=False)
        row = {'pitch_model': path, 'threshold': float(threshold), 'onsets': onset_name, 'takes': {}}
        for take in TAKES:
            times = onsets[take, onset_name]
            sets = rrm.predict_probability(model, audio[take], times, 'v1', 192) >= float(threshold)
            notes = [(float(onset), [int(i) for i in np.flatnonzero(found)]) for onset, found in zip(times, sets)]
            stem = args.out / f'{take}_{label}'
            rrm.render(stem, notes, len(audio[take]) / RATE, audio[take])
            with open(f'{stem}_events.csv', 'w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['onset_s', 'pitch_classes'])
                writer.writerows([(round(onset, 3), ' '.join(rrm.NAMES[i] for i in classes) or '-')
                                  for onset, classes in notes])
            result = {'onsets': len(notes), 'silent_onsets': sum(not classes for _, classes in notes),
                      'notes': sum(len(classes) for _, classes in notes)}
            if take in LABELS:
                score = scorer.score(scorer.read_labels(LABELS[take]),
                                     [(onset, frozenset(rrm.NAMES[i] for i in classes)) for onset, classes in notes])
                group = score['groups']['all']
                result.update(attacks_found=group['onsets_found'], attacks_required=group['onsets_required'],
                              exact=group['end_to_end_exact'], events=group['pitch_events'],
                              false_notes=score['false_notes_total'])
            row['takes'][take] = result
            print(label, take, result, flush=True)
        summary['candidates'][label] = row
        del model
        tf.keras.backend.clear_session()
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
