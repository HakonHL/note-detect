#!/usr/bin/env python3
"""Offline replay of the firmware DSP onset proposer (event_pitch.c propose()) with onset-model confirmation.

The firmware frontend (axon_audio/src/pitch_frontend.c + CMSIS-DSP FFT) is compiled for the host and fed int16 PCM.
"""

import argparse
import csv
import ctypes
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from check_pitch_frontend import build_library
from event_midi_prototype import event_features
from prepare_onset_training_data import RATE, audio_window, rows
from preview_negative_onsets import load_source
from replay_onset_proposals import confirmation_recordings, match
from scipy.signal import resample_poly

THRESHOLDS = (3., 5., 8.)
DEVICE_THRESHOLD, DEVICE_MERGE_MS = 8., 80
HOP_S = 64 / RATE
NN_POST_S = .096
MODELS = {'pilot_20261110': Path('artifacts/onset_detector_pilot_20261110'),
          'no_slides_20261113': Path('artifacts/onset_no_slides_training_20261113')}
SEEDS = (42, 43, 44)


def load_frontend(sdk, directory):
    path = Path(directory) / 'frontend.so'
    build_library(sdk, path)
    library = ctypes.CDLL(str(path))
    library.pitch_frontend_push.argtypes = [ctypes.c_int16]
    library.pitch_frontend_push.restype = ctypes.c_bool
    library.pitch_frontend_frames.restype = ctypes.c_uint32
    library.pitch_frontend_latest.restype = ctypes.POINTER(ctypes.c_float)
    return library


def frame_scores(library, pcm):
    """Per-frame (score, audible) exactly as computed in propose() before the peak test."""
    assert library.pitch_frontend_init() == 0
    previous = np.zeros(96, np.float32)
    history = np.zeros(50, np.float32)
    count = 0
    scores, audible = [], []
    push = library.pitch_frontend_push
    for sample in pcm.tolist():
        if not push(sample):
            continue
        frame = library.pitch_frontend_frames()
        bands = np.ctypeslib.as_array(library.pitch_frontend_latest(), (96,)).copy()
        level = np.clip((bands + np.float32(100)) / np.float32(100), 0, 1).astype(np.float32)
        flux = np.float32(np.maximum(0, level - previous).sum(dtype=np.float32) / np.float32(96))
        previous = level
        used = min(count, 50)
        score = np.float32(0)
        if used:
            values = history[:used]
            baseline = np.float32(np.median(values))
            spread = np.float32(np.median(np.abs(values - baseline)))
            score = np.float32((flux - baseline) / max(np.float32(1.4826) * spread, np.float32(.002)))
        history[count % 50] = 0 if frame == 1 else flux
        count += 1
        assert frame == len(scores) + 1
        scores.append(float(score))
        audible.append(bool(bands.max() > -70))
    return np.array(scores), np.array(audible)


def proposals(scores, audible, threshold):
    """propose() peak picking with 16 ms refractory; returns [(onset_frame, proposed_frame, score)]."""
    result, last = [], 0
    for index in range(2, len(scores)):
        frame = index + 1
        peak = scores[index - 1]
        if (frame >= 28 and peak >= threshold and peak > scores[index - 2] and peak >= scores[index]
                and audible[index - 1] and frame - last >= 4):
            last = frame
            result.append((frame - 4, frame, float(peak)))
    return result


def first_wins(items, merge_ms):
    kept = []
    for item in items:
        if not kept or (item[0] - kept[-1][0]) * 4 > merge_ms:
            kept.append(item)
    return kept


def recordings():
    for name, audio, events, provenance in confirmation_recordings(False):
        training = 'excluded' if ('Slide5-7' in name or provenance != 'onset_training_source_not_independent') else 'train'
        yield name, audio, events, training
    archive = 'recordings/onset2.zip!onset2/'
    packs = {'singlepick': Path('artifacts/onset2_singlepick_approved_20261112/events.csv'),
             'updownstrums': Path('artifacts/onset2_updownstrums_approved_20261112/events.csv')}
    natural = [{'onset_s': row['start_s'], 'end_s': row['start_s'], 'technique': 'unspecified'}
               for row in rows('artifacts/onset2_label_review_20261112_v12/annotations.csv')
               if row['source_file'] == 'onset2/natural.wav']
    for stem in ('singlepick', 'updownstrums', 'natural', 'quietnoise'):
        mono, rate, _ = load_source(archive + stem + '.wav')
        audio = resample_poly(mono, RATE, rate).astype(np.float32)
        events = rows(packs[stem]) if stem in packs else natural if stem == 'natural' else []
        yield f'onset2/{stem}.wav', audio, events, 'train'


def model_probabilities(windows):
    import tensorflow as tf
    features = np.stack([event_features(window, .1, post_ms=96) for window in windows])
    result = {}
    for name, directory in MODELS.items():
        saved = json.loads((directory / 'scores.json').read_text())['scores']
        for seed in SEEDS:
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(directory / f'float_seed{seed}.keras', compile=False)
            logits = model.predict(features, batch_size=256, verbose=0).reshape(-1)
            result[(name, seed)] = (1 / (1 + np.exp(-np.clip(logits, -80, 80))),
                                    saved[str(seed)]['selected_validation']['threshold'])
    return result


def score(times, events, duration):
    hits, extra = match(times, events)
    found = Counter(events[index]['technique'] for index in hits)
    totals = Counter(event['technique'] for event in events)
    return {'events': len(events), 'matched': len(hits), 'extra': extra, 'duration_s': duration,
            'timing_ms': [1000 * value for value in hits.values()],
            'by_technique': {key: [found[key], value] for key, value in sorted(totals.items())}}


def pooled(results):
    techniques = Counter()
    totals = Counter()
    for result in results:
        for key, (found, count) in result['by_technique'].items():
            techniques[key] += found
            totals[key] += count
    timing = [value for result in results for value in result['timing_ms']]
    minutes = sum(result['duration_s'] for result in results) / 60
    events = sum(result['events'] for result in results)
    extra = sum(result['extra'] for result in results)
    return {'matched': sum(result['matched'] for result in results), 'events': events,
            'recall': round(sum(result['matched'] for result in results) / events, 4) if events else None,
            'extra': extra, 'extra_per_minute': round(extra / minutes, 2),
            'median_timing_ms': round(float(np.median(timing)), 1) if timing else None,
            'by_technique': {key: f'{techniques[key]}/{totals[key]}' for key in sorted(totals)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/device_onset_simulation_20261113'))
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError(f'Refusing to overwrite {args.out}')
    loaded, keys, windows = [], [], []
    with tempfile.TemporaryDirectory(prefix='device-onsets-') as temporary:
        library = load_frontend(args.sdk, temporary)
        for name, audio, events, training in recordings():
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
            scores, audible = frame_scores(library, pcm)
            found = {threshold: proposals(scores, audible, threshold) for threshold in THRESHOLDS}
            duration = len(pcm) / RATE
            for items in found.values():
                for onset, _, _ in items:
                    if (name, onset) not in keys and onset * HOP_S + NN_POST_S <= duration:
                        keys.append((name, onset))
                        windows.append(audio_window(audio, onset * HOP_S))
            loaded.append((name, events, training, duration, found, hashlib.sha256(pcm.tobytes()).hexdigest()))
            print(f'{name}: {len(pcm) / RATE:.1f}s, events {len(events)}, '
                  f'proposals {[len(found[t]) for t in THRESHOLDS]}', flush=True)
    probabilities = model_probabilities(windows)
    lookup = {key: index for index, key in enumerate(keys)}
    configurations = {}
    detail = []
    for name, events, training, duration, found, pcm_hash in loaded:
        def accepted(items, model, seed):
            values, threshold = probabilities[(model, seed)]
            return [item for item in items if (name, item[0]) in lookup and values[lookup[(name, item[0])]] >= threshold]
        for threshold in THRESHOLDS:
            raw = found[threshold]
            variants = {f'dsp{threshold:g}_merge80': first_wins(raw, DEVICE_MERGE_MS),
                        f'dsp{threshold:g}_raw': raw}
            for model in MODELS:
                for seed in SEEDS:
                    variants[f'dsp{threshold:g}_merge80_then_{model}_s{seed}'] = accepted(
                        first_wins(raw, DEVICE_MERGE_MS), model, seed)
                    variants[f'dsp{threshold:g}_{model}_s{seed}_then_merge80'] = first_wins(
                        accepted(raw, model, seed), DEVICE_MERGE_MS)
            for variant, items in variants.items():
                result = score([onset * HOP_S for onset, _, _ in items], events, duration)
                configurations.setdefault(variant, []).append((training, result))
                detail.append({'source': name, 'training': training, 'pcm_sha256': pcm_hash, 'variant': variant,
                               'events': result['events'], 'matched': result['matched'], 'extra': result['extra'],
                               'duration_s': round(duration, 3)})
    summary = {variant: {group: pooled([result for training, result in results if training in members])
                         for group, members in (('excluded_from_training', ('excluded',)),
                                                ('training_sources', ('train',)), ('all', ('train', 'excluded')))}
               for variant, results in configurations.items()}
    args.out.mkdir(parents=True)
    with (args.out / 'per_source.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    with (args.out / 'proposals.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source', 'onset_s'] + [f'{model}_s{seed}' for model, seed in probabilities])
        for index, (name, onset) in enumerate(keys):
            writer.writerow([name, round(onset * HOP_S, 4)] +
                            [round(float(values[index]), 5) for values, _ in probabilities.values()])
    report = {
        'device_reference': {'source': 'axon_audio/src/event_pitch.c propose()', 'threshold': DEVICE_THRESHOLD,
                             'merge_ms': DEVICE_MERGE_MS, 'peak_gate_db': -70, 'onset_offset_frames': 4,
                             'warmup_frames': 28, 'refractory_frames': 4},
        'model_thresholds': {f'{model}_s{seed}': threshold for (model, seed), (_, threshold) in probabilities.items()},
        'matching': '-30 ms .. +50 ms one-to-one; slides anywhere until arrival +50 ms',
        'limitations': 'File PCM at recorded level, not PCM1808 capture; the -70 dB peak gate is level dependent. '
                       'Flux is summed in NumPy float32 (pairwise), not sequentially as in C. Onset model features '
                       '(event_midi_prototype.event_features) are host-only and not yet on device. Training sources '
                       'and the 160 validation crops are not independent; Slide5-7, reference, noise are excluded '
                       'from no_slides training but Slide5-7 was in the older pilot training. Model thresholds were '
                       'selected on crop validation. Ringmute/chordslides unlabeled and omitted.',
        'summary': summary,
    }
    (args.out / 'report.json').write_text(json.dumps(report, indent=2))
    print('Saved', args.out.resolve())


if __name__ == '__main__':
    main()
