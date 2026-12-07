#!/usr/bin/env python3
"""Compare onset-gate models on labelled takes and noise recordings with the offline routes (flux3 + rise + high).

Usage: evaluate_onset_models.py --out FILE.json label=models_dir [label=models_dir ...]
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.signal import resample_poly

import render_riff_midi as rrm
import score_labelled_take as scorer
from onset_grouping_benchmark import pair
from simulate_device_onsets import HOP_S, frame_scores, load_frontend, proposals
from stream_onset_experiments import RATE, load, merge

ROUTES = ('flux3', 'rise10_abs50', 'high10')
THRESHOLDS = (.5, .8, .9, .95)
ROOT = Path('artifacts')
LABELS = {'ref': ROOT / 'ref_labels_20261119/labels.csv', 'ref1': ROOT / 'new_ref_labels_20261126/ref1_labels.csv'}
SOURCES = {'ref': 'recordings/new3.zip!new3/ref.wav', 'ref1': 'recordings/new_ref.zip!new_ref/ref1.wav',
           'testriff6_1': 'recordings/new3.zip!new3/testriff6_1.wav',
           'slidingnoise': 'recordings/new3.zip!new3/slidingnoise.wav'}
SCRAPE_VALIDATION_FROM = .8


def candidates(audio, flux, audible):
    found = rrm.routes(audio, flux, audible)
    found['flux3'] = [(onset * HOP_S, frame * HOP_S, score) for onset, frame, score in proposals(flux, audible, 3.)]
    return found


def gated(found, probability, threshold):
    return merge([[(onset, max(decision, onset + .096), *rest) for onset, decision, *rest in found[route]
                   if probability.get(onset, 0.) >= threshold] for route in ROUTES], .08, refine=(1,))


def load_takes(sdk):
    takes = {}
    with tempfile.TemporaryDirectory(prefix='onset-frontend-') as temporary:
        library = load_frontend(sdk, temporary)
        for name, source in SOURCES.items():
            mono, rate, _ = rrm.load_source(source)
            pcm = np.clip(np.rint(resample_poly(mono, RATE, rate) * 32768), -32768, 32767).astype(np.int16)
            audio = pcm.astype(np.float32) / 32768
            takes[name] = {'audio': audio, 'found': candidates(audio, *frame_scores(library, pcm))}
    for source in load(ROOT / 'dsp_stream_experiments_20261113/sources.pkl', None):
        if source['name'] in ('onset2/natural.wav', 'onset2/quietnoise.wav'):
            takes[Path(source['name']).stem] = {'audio': source['audio'], 'events': source['events'],
                                                'found': candidates(source['audio'], source['flux'], source['audible'])}
    return takes


def evaluate(model, takes):
    probability = {name: rrm.onset_probability(model, take['audio'], take['found']) for name, take in takes.items()}
    report = {}
    for threshold in THRESHOLDS:
        onsets = {name: [onset for onset, _ in gated(take['found'], probability[name], threshold)]
                  for name, take in takes.items()}
        row = {'riff_onsets': len(onsets['testriff6_1']), 'quietnoise_per_min': round(
            60 * len(onsets['quietnoise']) / (len(takes['quietnoise']['audio']) / RATE), 1)}
        scrape_s = len(takes['slidingnoise']['audio']) / RATE
        tail = [onset for onset in onsets['slidingnoise'] if onset >= SCRAPE_VALIDATION_FROM * scrape_s]
        row['scrape_tail_per_min'] = round(60 * len(tail) / ((1 - SCRAPE_VALIDATION_FROM) * scrape_s), 1)
        matched = len(pair(onsets['natural'], takes['natural']['events']))
        row['natural'] = {'matched': matched, 'events': len(takes['natural']['events']),
                          'extra': len(onsets['natural']) - matched}
        for name, path in LABELS.items():
            result = scorer.score(scorer.read_labels(path), [(onset, frozenset()) for onset in onsets[name]])
            optional = result['optional']['event_optional']
            row[name] = {'found': result['groups']['all']['onsets_found'],
                         'required': result['groups']['all']['onsets_required'],
                         'legato_found': result['groups']['legato']['onsets_found'],
                         'legato_required': result['groups']['legato']['onsets_required'],
                         'optional_found': sum(optional.values()) - optional['not_detected'],
                         'extra': result['extra_detections'], 'onsets': len(onsets[name])}
        report[str(threshold)] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='label=models_dir')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    args = parser.parse_args()
    takes = load_takes(args.sdk)
    report = {}
    for item in args.runs:
        label, directory = item.split('=', 1)
        for path in sorted(Path(directory).glob('float_seed*.keras')):
            seed = path.stem.removeprefix('float_seed')
            rows = evaluate(tf.keras.models.load_model(path, compile=False), takes)
            report[f'{label}_s{seed}'] = rows
            for threshold, row in rows.items():
                ref, ref1, natural = row['ref'], row['ref1'], row['natural']
                print(f"{label[:14]:14s} s{seed} thr {threshold:4s} | ref {ref['found']}/{ref['required']} "
                      f"legato {ref['legato_found']}/{ref['legato_required']} extra {ref['extra']:2d} "
                      f"| ref1 {ref1['found']}/{ref1['required']} hammer {ref1['legato_found']}/{ref1['legato_required']}"
                      f"+{ref1['optional_found']}/3 extra {ref1['extra']:2d} "
                      f"| natural {natural['matched']}/{natural['events']} extra {natural['extra']:2d} "
                      f"| quiet {row['quietnoise_per_min']:4.1f}/min scrape {row['scrape_tail_per_min']:4.1f}/min "
                      f"| riff {row['riff_onsets']}", flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
