#!/usr/bin/env python3
"""Listening preview of noise.mp3 triggers the model-gated multi-route proposer adds over the current device."""

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from preview_negative_onsets import context, load_source
from prepare_onset_training_data import audio_window, rows, write_rows
from scipy.signal import resample_poly
from simulate_device_onsets import HOP_S, proposals
from stream_onset_experiments import (RATE, bright, causal_level, decaying_peak, merge, model_gate,
                                      rise_candidates)

SOURCE = 'recordings/realchords/pickup/noise.mp3'
OUT = Path('artifacts/noise_trigger_review_20261113')
SEED = 42
ROUTES = ('flux8', 'rise10_abs50', 'high10')


def scraping_crops():
    out = Path('artifacts/scraping_negative_crops_20261114_v2')
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    feedback_path = Path('artifacts/noise_mixed_events_feedback_20261113.json')
    feedback = json.loads(feedback_path.read_text())
    excluded = {item['review_id'] for item in feedback.get('negative_exclusions', [])}
    candidates = [item for item in feedback['interval_feedback'][-1]['candidates']
                  if item['review_id'] not in excluded]
    review = {row['review_id']: row for row in rows(OUT / 'review.csv')}
    mono, rate, source_hash = load_source(SOURCE)
    if source_hash != feedback['source_sha256']:
        raise ValueError('Source changed since review')
    audio = resample_poly(mono, RATE, rate).astype(np.float32)
    audio = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16).astype(np.float32) / 32768
    gain = json.loads((OUT / 'manifest.json').read_text())['review_gain']
    beep_length = round(.025 * RATE)
    beep = .3 * np.hanning(beep_length) * np.sin(2 * np.pi * 1200 * np.arange(beep_length) / RATE)
    examples, windows = [], []
    for candidate in candidates:
        row = review[candidate['review_id']]
        center = float(row['source_time_s'])
        if center != candidate['source_time_s'] or not .1 <= center <= len(audio) / RATE - .096:
            raise ValueError('Invalid reviewed crop')
        windows.append(audio_window(audio, center))
        examples.append({'example_id': len(examples), 'review_id': row['review_id'],
                         'source_id': SOURCE, 'source_sha256': source_hash,
                         'group': 'recorded_mixed_noise:noise.mp3', 'split': 'train', 'center_s': center,
                         'label': 0, 'category': 'non_musical_sliding_noise',
                         'status': 'user_selected_negative', 'preview_beep_s': len(examples) + .1,
                         'clip_wav': f'clips/{row["review_id"]}.wav'})
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    with sf.SoundFile(out / 'scraping_negative_crops_beeps.wav', 'w', samplerate=RATE,
                      channels=2, subtype='PCM_24') as stream:
        for example, window in zip(examples, windows):
            sf.write(out / example['clip_wav'], window, RATE, subtype='FLOAT')
            segment = np.zeros((RATE, 2), np.float32)
            segment[:len(window), 0] = window * gain
            first = round(.1 * RATE)
            segment[first:first + beep_length, 1] = beep
            if np.max(np.abs(segment)) >= 1:
                raise ValueError('Listening audio would clip')
            stream.write(segment)
    write_rows(out / 'examples.csv', examples)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows), labels=np.zeros(len(windows), np.int8),
                        split=np.full(len(windows), 'train'), sample_rate=RATE)
    manifest = {
        'source': SOURCE, 'source_sha256': source_hash, 'review_ids': [row['review_id'] for row in examples],
        'negative_exclusions': feedback.get('negative_exclusions', []),
        'approval_date': '2026-11-14',
        'approval_basis': 'User selected playback26-45s scraping and explicitly requested negative sliding crops; '
                  'weak incidental picks are not to expand this review task. '
                  'User subsequently excluded the final two crops T022 and T023 because they sound like picks.',
        'examples': len(examples), 'sample_rate': RATE, 'pre_s': .1, 'post_s': .096,
        'preview': 'Normal speed, one second per crop: 196ms audio left then804ms silence; '
                   '25ms1200Hz beep right at100ms. No extra source context.',
        'review_gain': gain, 'training_audio': 'Unamplified FLOAT mono WAVs and windows.npz, no beeps or silence separators. '
                                               '16-bit PCM quantization matches the source used in the reviewed simulation.',
        'policy': 'Negative-only train supplement, entire mixed recording excluded from validation/test and '
                  'blanket negative mining. Other candidates remain unassigned. No independent acoustic '
                  'verification or weak-pick search; selection follows user feedback.',
        'feedback_sha256': hashlib.sha256(feedback_path.read_bytes()).hexdigest(),
        'training_started': False, 'existing_dataset_or_models_modified': False,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Saved', len(examples), 'scraping crops and', len(examples), 'second preview:', out.resolve())


def main():
    if OUT.exists():
        raise ValueError(f'Refusing to overwrite {OUT}')
    cache = Path('artifacts/dsp_stream_experiments_20261113/sources.pkl')
    source = next(item for item in pickle.loads(cache.read_bytes()) if item['name'] == SOURCE)
    audio = source['audio']
    source['duration'] = len(audio) / RATE
    level = causal_level(audio)
    high = sosfilt(butter(4, 3000, 'highpass', fs=RATE, output='sos'), audio)
    high_level = causal_level(high)
    source['flux8'] = [(onset * HOP_S, frame * HOP_S, score)
                       for onset, frame, score in proposals(source['flux'], source['audible'], 8.)]
    source['rise10_abs50'] = rise_candidates(level, decaying_peak(level, 10), 10, (10, 30), abs_floor=-50.)
    source['high10'] = bright(audio, high, rise_candidates(high_level, decaying_peak(high_level, 10), 10, (10, 30),
                                                           min_rise=9., floor_db=-13., abs_floor=-75.), -22.)
    threshold, accepted = model_gate([source], ROUTES, seeds=(SEED,))[SEED]
    accepted = accepted[SOURCE]
    device = merge([source['flux8']], .08)
    proposed = merge([accepted[route] for route in ROUTES], .08, refine=(1,))
    origin = {round(item[0], 6): route for route in reversed(ROUTES) for item in source[route]}
    added = [(onset, decision) for onset, decision in proposed
             if all(abs(onset - other) > .03 for other, _ in device)]
    gain = min(100., .8 / max(float(np.max(np.abs(audio))), 1e-12))
    beep_length = round(.025 * RATE)
    beep = .3 * np.hanning(beep_length) * np.sin(2 * np.pi * 1200 * np.arange(beep_length) / RATE)
    OUT.mkdir(parents=True)
    rows = []
    with sf.SoundFile(OUT / 'noise_added_triggers_with_context.wav', 'w', samplerate=RATE, channels=2,
                      subtype='PCM_24') as stream:
        for index, (onset, decision) in enumerate(added):
            segment, padded_before, padded_after = context(audio, onset)
            stereo = np.zeros((2 * RATE, 2), np.float32)
            stereo[:, 0] = segment * gain
            stereo[RATE:RATE + beep_length, 1] = beep
            stream.write(stereo)
            rows.append({'review_id': f'T{index + 1:03d}', 'preview_start_s': 2 * index,
                         'preview_beep_s': 2 * index + 1, 'source_time_s': round(onset, 4),
                         'decision_s': round(decision, 4), 'route': origin.get(round(onset, 6), 'unknown'),
                         'padded_before_s': padded_before, 'padded_after_s': padded_after,
                         'label': '', 'status': 'unverified', 'reviewer_notes': ''})
    with (OUT / 'review.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        'source': SOURCE, 'source_sha256': hashlib.sha256(Path(SOURCE).read_bytes()).hexdigest(),
        'variant': f'model_s{SEED}_t{threshold}_flux8+rise10_abs50+high10_gap80_refine',
        'device_triggers': len(device), 'proposed_triggers': len(proposed), 'added_triggers': len(added),
        'added_definition': 'Proposed trigger more than 30 ms from every current-device trigger.',
        'review_gain': gain,
        'format': 'Normal speed 16 kHz; guitar/noise left, 25 ms 1200 Hz beep right at 1 s of each 2 s segment.',
        'question': 'Is there a real musical attack at the beep, or only handling/contact noise?',
        'labels': 'Blank; not training data until reviewed.',
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scraping-crops', action='store_true')
    args = parser.parse_args()
    if args.scraping_crops:
        scraping_crops()
    else:
        main()
