#!/usr/bin/env python3
"""Score pitch-model runs on the real takes with fixed onsets, at the validation threshold and over a threshold sweep.

Usage: benchmark_pitch_run.py --out DIR label=run_dir [label=run_dir ...]
Seeds and thresholds come from the SEED lines of <run_dir>.log, so partly finished runs can be scored.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import score_labelled_take as scorer

ROOT = Path('artifacts')
SWEEP = (.5, .55, .6, .65, .7, .75, .8)
ONSETS = {'ref': ROOT / 'muted_ab_listening_20261126/ref_current_events.csv',
          'testriff6_1': ROOT / 'muted_ab_listening_20261126/testriff6_1_current_events.csv',
          'ref1': ROOT / 'new_ref_listening_20261126/ref1_current_seed44_events.csv'}
BOUNDARY_S = .15


def seeds_of(run):
    log = Path(f'{run}.log')
    found = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.startswith('SEED '):
                _, seed, payload = line.split(' ', 2)
                found[seed] = json.loads(payload)
    scores = run / 'scores.json'
    if scores.exists():
        found.update(json.loads(scores.read_text())['seeds'])
    return {seed: row for seed, row in found.items() if (run / f'float_seed{seed}.keras').exists()}


def load_takes():
    from render_riff_midi import RATE, load_source

    def audio(source):
        mono, rate, _ = load_source(source)
        data = resample_poly(mono, RATE, rate).astype(np.float32)
        return np.clip(np.rint(data * 32768), -32768, 32767).astype(np.int16).astype(np.float32) / 32768

    def onsets(name):
        return np.array([float(row['onset_s']) for row in csv.DictReader(ONSETS[name].open())])

    ref_rows = list(csv.DictReader((ROOT / 'ref_labels_20261119/labels.csv').open()))
    acd_rows = list(csv.DictReader((ROOT / 'acd_v2_reference_review_20261030/labels.csv').open()))
    review = list(csv.DictReader((ROOT / 'natural_slides_muted_pick_review_20261119/review.csv').open()))
    chords = list(csv.DictReader((ROOT / 'testriff6_1_chords_20261126/chords.csv').open()))
    riff_onsets = onsets('testriff6_1')
    starts = np.array([float(row['start_s']) for row in chords])
    scored = np.min(np.abs(riff_onsets[:, None] - starts[None, 1:]), axis=1) >= BOUNDARY_S
    allowed = [frozenset(chords[i]['pitch_classes'].split()) for i in np.searchsorted(starts, riff_onsets, side='right') - 1]
    slides = lambda label: [float(row['source_marker_s']) for row in review if row['confirmed_label'] == label]
    return {
        'ref': {'audio': audio('recordings/new3.zip!new3/ref.wav'), 'times': onsets('ref'),
                'labels': scorer.read_labels(ROOT / 'ref_labels_20261119/labels.csv')},
        'ref_oracle': {'take': 'ref', 'times': np.array([float(row['time_s']) for row in ref_rows])},
        'ref1': {'audio': audio('recordings/new_ref.zip!new_ref/ref1.wav'), 'times': onsets('ref1'),
                 'labels': scorer.read_labels(ROOT / 'new_ref_labels_20261126/ref1_labels.csv')},
        'acd': {'audio': audio('recordings/acd_v2.zip!acd_v2/ref.wav'),
                'times': np.array([float(row['onset_s']) for row in acd_rows]),
                'truth': [frozenset(re.sub(r'[0-9]+', '', token) for token in re.split(r'[\s+]+', row['notes'].strip())
                                    if token) for row in acd_rows]},
        'testriff6_1': {'audio': audio('recordings/new3.zip!new3/testriff6_1.wav'), 'times': riff_onsets,
                        'scored': scored, 'allowed': allowed},
        'natural': {'audio': audio('recordings/onset2.zip!onset2/natural.wav'),
                    'times': np.array([float(row['marker_s']) for row in
                                       csv.DictReader((ROOT / 'natural_muted_picks_20261119/crops.csv').open())])},
        'slides': {'audio': audio('recordings/new3.zip!new3/naturalwithslides.wav'),
                   'times': np.array(slides('muted') + slides('questionable_audible_harmonics') + slides('not_muted')),
                   'groups': (len(slides('muted')), len(slides('questionable_audible_harmonics')), len(slides('not_muted')))},
    }


def metrics(probability, takes, threshold):
    from render_riff_midi import NAMES

    def sets(name):
        return [frozenset(NAMES[k] for k in np.flatnonzero(row >= threshold)) for row in probability[name]]

    def labelled(name, times_name=None):
        take = takes[name]
        result = scorer.score(take['labels'], list(zip(map(float, takes[times_name or name]['times']), sets(times_name or name))))
        group = result['groups']['all']
        return {'attacks_found': group['onsets_found'], 'attacks_required': group['onsets_required'],
                'exact': group['end_to_end_exact'], 'events': group['pitch_events'], 'notes_correct': group['notes_correct'],
                'notes_missed': group['notes_missed'], 'false_notes': result['false_notes_total'],
                'no_pitch_events_with_wrong_note': result['optional']['pitch_optional']['wrong_pitch']}

    riff, riff_sets = takes['testriff6_1'], sets('testriff6_1')
    used = [(got, allowed) for got, allowed, keep in zip(riff_sets, riff['allowed'], riff['scored']) if keep]
    muted, questionable, contrast = takes['slides']['groups']
    slide_sets, natural_sets = sets('slides'), sets('natural')
    return {
        'ref': labelled('ref'), 'ref_oracle': labelled('ref', 'ref_oracle'), 'ref1': labelled('ref1'),
        'acd_exact': sum(got == truth for got, truth in zip(sets('acd'), takes['acd']['truth'])),
        'riff': {'strums': len(used), 'correct_notes': sum(len(got & allowed) for got, allowed in used),
                 'wrong_notes': sum(len(got - allowed) for got, allowed in used),
                 'silent_strums': sum(not got for got, _ in used),
                 'full_chords': sum(got == allowed for got, allowed in used)},
        'muted_silent_of_10': sum(not got for got in natural_sets + slide_sets[:muted]),
        'questionable_silent_of_5': sum(not got for got in slide_sets[muted:muted + questionable]),
        'real_notes_kept_of_2': sum(bool(got) for got in slide_sets[muted + questionable:]),
    }


def benchmark(run, takes):
    import tensorflow as tf
    from render_riff_midi import predict_probability

    scores_path = run / 'scores.json'
    meta = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    post_ms = meta.get('post_ms', 192)
    pre_ms = meta.get('pre_ms', 96)
    report = {}
    for seed, row in sorted(seeds_of(run).items()):
        model = tf.keras.models.load_model(run / f'float_seed{seed}.keras', compile=False)
        probability = {name: predict_probability(model, takes[take.get('take', name)]['audio'], take['times'], 'v1', post_ms, pre_ms=pre_ms)
                       for name, take in takes.items()}
        report[seed] = {
            'threshold': row['threshold'], 'validation_weighted_error': row['validation_errors']['mean_weighted_error'],
            'synthetic': {'heldout': row['heldout_test']['exact'], **{f'heldout_{kind}': value for kind, value in
                                                                      row['heldout_test']['exact_by_kind'].items()},
                          'chord': row['chord_test']['exact'], **{kind: value for kind, value in
                                                                  row['chord_test']['exact_by_kind'].items()},
                          'chord_extra_notes': row['chord_test']['extra_notes'],
                          'random': row.get('random_test', {}).get('exact')},
            'real': metrics(probability, takes, row['threshold']),
            'sweep': {str(threshold): metrics(probability, takes, threshold) for threshold in SWEEP}}
        del model
        tf.keras.backend.clear_session()
    return report


def line(label, seed, row):
    real, synthetic = row['real'], row['synthetic']
    return (f"{label[:26]:26s} s{seed} thr {row['threshold']:.2f} | chord {100 * synthetic['chord']:4.1f} held {100 * synthetic['heldout']:4.1f} "
            f"| riff ok {real['riff']['correct_notes']:3d} wrong {real['riff']['wrong_notes']:2d} silent {real['riff']['silent_strums']:2d} "
            f"| ref {real['ref']['exact']:2d}/{real['ref']['events']} f{real['ref']['false_notes']:2d} "
            f"| ref1 {real['ref1']['exact']:2d}/{real['ref1']['events']} f{real['ref1']['false_notes']:2d} "
            f"| acd {real['acd_exact']:2d} | muted {real['muted_silent_of_10']:2d}/10 real {real['real_notes_kept_of_2']}/2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='label=run_dir')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    takes = None
    for item in args.runs:
        label, run = item.split('=', 1)
        target = args.out / f'{label}.json'
        if target.exists() and not args.force:
            report = json.loads(target.read_text())
        else:
            if not seeds_of(Path(run)):
                print(f'{label}: no finished seeds in {run}')
                continue
            takes = takes or load_takes()
            report = {'run': run, 'seeds': benchmark(Path(run), takes)}
            target.write_text(json.dumps(report, indent=2))
        for seed, row in report['seeds'].items():
            print(line(label, seed, row), flush=True)


if __name__ == '__main__':
    main()
