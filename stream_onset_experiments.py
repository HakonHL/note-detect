#!/usr/bin/env python3
"""Streaming DSP onset experiments: causal ports of the labelling detector against the firmware flux proposer.

Every detector reports (onset_s, decision_s): decision_s is the earliest time all audio it used was available.
"""

import argparse
import csv
import itertools
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

from onset_grouping_benchmark import pair
from replay_onset_proposals import UNREVIEWED_SOURCES
from simulate_device_onsets import HOP_S, frame_scores, load_frontend, proposals, recordings

RATE = 16000
HOP = 32
WINDOW = 160
NOISE = ('controlled_silence', 'controlled_noise_rms_3', 'controlled_noise_rms_40', 'controlled_noise_rms_100',
         'onset2/quietnoise.wav')


def causal_level(audio):
    """10 ms trailing RMS in dB every 2 ms; frame i covers samples ending at i*HOP."""
    squares = np.r_[0., np.cumsum(audio.astype(np.float64)**2)]
    ends = np.arange(len(audio) // HOP + 1) * HOP
    power = (squares[ends] - squares[np.maximum(0, ends - WINDOW)]) / WINDOW
    return 10 * np.log10(np.maximum(power, 1e-14))


def decaying_peak(level, decay_db_per_s):
    peak, current, step = np.empty_like(level), -140., decay_db_per_s * HOP / RATE
    for index, value in enumerate(level):
        current = max(value, current - step)
        peak[index] = current
    return peak


def rise_candidates(level, peak, top_ms=30, held_ms=(20, 50), min_rise=6., slow_rise=9., slope_db=6., floor_db=-30.,
                    abs_floor=-60., valley_ms=30):
    """Causal valley-rise: slope over the last 10 ms, valley in the preceding 30 ms, then bounded confirmation."""
    span, back = 5, valley_ms // 2
    top_frames, held = top_ms // 2, (held_ms[0] // 2, held_ms[1] // 2)
    slope = np.r_[np.zeros(span), level[span:] - level[:-span]]
    steep, _ = find_peaks(slope, height=slope_db / 2, distance=span)
    lookahead = max(span, top_frames, held[1])
    found = []
    for index in steep:
        if index + lookahead >= len(level):
            continue
        first = max(0, index - span - back)
        valley = first + int(np.argmin(level[first:index + 1]))
        top = float(level[index:index + top_frames + 1].max())
        rise = top - level[valley]
        sustained = np.median(level[index + held[0]:index + held[1] + 1]) - level[valley]
        if (top < max(abs_floor, peak[index + lookahead] + floor_db)
                or rise < (min_rise if slope[index] >= slope_db else slow_rise) or sustained < min_rise):
            continue
        reached = valley + int(np.argmax(level[valley:index + top_frames + 1] >= level[valley] + .2 * rise))
        found.append(((reached * HOP - WINDOW / 2) / RATE, (index + lookahead) * HOP / RATE, rise))
    return found


def bright(audio, high, items, threshold_db):
    def mean_db(signal, time):
        first = round((time + .02) * RATE)
        return 10 * np.log10(max(float(np.mean(signal[first:first + 480]**2)), 1e-14))
    return [(onset, max(decision, onset + .05), rise) for onset, decision, rise in items
            if onset + .05 <= len(audio) / RATE and mean_db(high, onset) - mean_db(audio, onset) >= threshold_db]


def merge(streams, gap_s, refine=()):
    """Emit in decision order; drop a proposal whose onset is within gap_s of an emitted one.

    Proposals from streams listed in refine may instead replace the onset time of that emitted event."""
    emitted = []
    tagged = [(item, number) for number, stream in enumerate(streams) for item in stream]
    for (onset, decision, *_), number in sorted(tagged, key=lambda pair: pair[0][1]):
        close = [index for index in range(max(0, len(emitted) - 8), len(emitted))
                 if abs(onset - emitted[index][0]) <= gap_s]
        if not close:
            emitted.append([onset, decision, number])
        elif number in refine and emitted[close[-1]][2] not in refine:
            emitted[close[-1]][0] = onset
            emitted[close[-1]][2] = number
    return sorted((onset, decision) for onset, decision, _ in emitted)


def evaluate(items, events, duration):
    times = [onset for onset, _ in items]
    pairs = pair(times, events)
    onsets = [float(event['onset_s']) for event in events]
    close = {index for index in range(len(events)) if len(onsets) > 1 and
             min(abs(onsets[index] - other) for position, other in enumerate(onsets) if position != index) <= .12}
    return {'events': len(events), 'matched': len(pairs), 'extra': len(items) - len(pairs), 'duration': duration,
            'close': len(close), 'close_matched': len(close & pairs.keys()),
            'error_ms': [1000 * (times[p] - onsets[i]) for i, p in pairs.items()],
            'delay_ms': [1000 * (items[p][1] - onsets[i]) for i, p in pairs.items()]}


def summarize(results):
    results = [(name, result) for name, result in results if name not in UNREVIEWED_SOURCES]
    labeled = [r for name, r in results if name not in NOISE]
    noise = [r for name, r in results if name in NOISE]
    matched, events = sum(r['matched'] for r in labeled), sum(r['events'] for r in labeled)
    extra = sum(r['extra'] for r in labeled)
    errors = [value for r in labeled for value in r['error_ms']]
    delays = [value for r in labeled for value in r['delay_ms']]
    precision = matched / max(matched + extra, 1)
    return {'recall': round(matched / events, 4), 'matched': matched, 'events': events, 'extra': extra,
            'precision': round(precision, 4), 'f1': round(2 * precision * matched / events / (precision + matched / events), 4),
            'close': f'{sum(r["close_matched"] for r in labeled)}/{sum(r["close"] for r in labeled)}',
            'noise_per_min': round(sum(r['extra'] for r in noise) / (sum(r['duration'] for r in noise) / 60), 2),
            'median_abs_error_ms': round(float(np.median(np.abs(errors))), 1),
            'median_error_ms': round(float(np.median(errors)), 1),
            'median_delay_ms': round(float(np.median(delays)), 1), 'p90_delay_ms': round(float(np.percentile(delays, 90)), 1)}


def model_gate(sources, keys, run_dir=Path('artifacts/onset_no_slides_training_20261113'), seeds=(42, 43, 44)):
    """Keep candidates the onset model accepts; its 96 ms context bounds the decision time."""
    import tensorflow as tf
    from event_midi_prototype import event_features
    from prepare_onset_training_data import audio_window
    unique = sorted({(index, round(item[0] * RATE)) for index, source in enumerate(sources) for key in keys
                     for item in source[key] if item[0] + .096 <= source['duration']})
    features = np.stack([event_features(audio_window(sources[index]['audio'], sample / RATE), .1, post_ms=96)
                         for index, sample in unique])
    saved = json.loads((run_dir / 'scores.json').read_text())['scores']
    result = {}
    for seed in seeds:
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(run_dir / f'float_seed{seed}.keras', compile=False)
        logits = model.predict(features, batch_size=512, verbose=0).reshape(-1)
        threshold = saved[str(seed)]['selected_validation']['threshold']
        passed = {key for key, logit in zip(unique, logits) if 1 / (1 + np.exp(-np.clip(logit, -80, 80))) >= threshold}
        result[seed] = (threshold, {source['name']: {key: [(onset, max(decision, onset + .096), *rest)
                                                           for onset, decision, *rest in source[key]
                                                           if (index, round(onset * RATE)) in passed]
                                                     for key in keys}
                                    for index, source in enumerate(sources)})
    print(f'model scored {len(unique)} candidates', flush=True)
    return result


def load(cache, sdk):
    if cache.exists():
        return [source for source in pickle.loads(cache.read_bytes()) if source['name'] not in UNREVIEWED_SOURCES]
    sources = []
    with tempfile.TemporaryDirectory(prefix='stream-onsets-') as temporary:
        library = load_frontend(sdk, temporary)
        for name, audio, events, _ in recordings():
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
            scores, audible = frame_scores(library, pcm)
            sources.append({'name': name, 'audio': pcm.astype(np.float32) / 32768, 'events': events,
                            'flux': scores, 'audible': audible})
            print('cached', name, flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(sources))
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/dsp_stream_experiments_20261113'))
    parser.add_argument('--stage', choices=('rise', 'combine', 'model'), default='rise')
    args = parser.parse_args()
    sources = load(args.out / 'sources.pkl', args.sdk)
    highpass = butter(4, 3000, 'highpass', fs=RATE, output='sos')
    for source in sources:
        source['level'] = causal_level(source['audio'])
        source['high'] = sosfilt(highpass, source['audio'])
        source['high_level'] = causal_level(source['high'])
        source['duration'] = len(source['audio']) / RATE
        for threshold in (5., 8.):
            found = proposals(source['flux'], source['audible'], threshold)
            source[f'flux{threshold:g}'] = [(onset * HOP_S, frame * HOP_S, score) for onset, frame, score in found]
        source['device'] = source['flux8']
    variants, per_source = {}, []

    def run(name, build):
        results = [(source['name'], evaluate(build(source), source['events'], source['duration'])) for source in sources]
        variants[name] = summarize(results)
        per_source.extend({'variant': name, 'source': source, 'events': result['events'], 'matched': result['matched'],
                           'extra': result['extra'], 'duration_s': round(result['duration'], 3)}
                          for source, result in results)
        print(f'{name:62s} {json.dumps(variants[name])}', flush=True)

    run('device_flux8_merge80', lambda s: merge([s['device']], .08))
    run('device_flux8_raw16', lambda s: merge([s['device']], .016))
    peaks = {}
    for source in sources:
        peaks[source['name']] = {decay: decaying_peak(source['level'], decay) for decay in (10, 30)}
    if args.stage == 'rise':
        for top, held, gap, floor, decay in itertools.product((10, 20, 30), ((10, 30), (20, 50)), (.04, .08),
                                                              (-60., -70.), (10, 30)):
            run(f'rise_top{top}_held{held[0]}-{held[1]}_gap{int(gap * 1000)}_abs{int(floor)}_decay{decay}',
                lambda s: merge([rise_candidates(s['level'], peaks[s['name']][decay], top, held, abs_floor=floor)], gap))
    else:
        for source in sources:
            peak = peaks[source['name']][10]
            high_peak = decaying_peak(source['high_level'], 10)
            for top, held in ((10, (10, 30)), (30, (20, 50))):
                source[f'rise{top}'] = rise_candidates(source['level'], peak, top, held)
                source[f'rise{top}_abs50'] = rise_candidates(source['level'], peak, top, held, abs_floor=-50.)
                source[f'rise{top}_strict'] = rise_candidates(source['level'], peak, top, held, min_rise=12.,
                                                              slow_rise=15., abs_floor=-50.)
                high = rise_candidates(source['high_level'], high_peak, top, held, min_rise=9., floor_db=-13.,
                                       abs_floor=-75.)
                source[f'high{top}'] = bright(source['audio'], source['high'], high, -22.)
    if args.stage == 'model':
        gated = model_gate(sources, ('flux5', 'flux8', 'rise10', 'rise10_abs50', 'rise10_strict', 'high10'))
        for flux in ('flux5', 'flux8'):
            run(f'{flux}+rise10_abs50+high_gap80_refine',
                lambda s: merge([s[flux], s['rise10_abs50'], s['high10']], .08, refine=(1,)))
            for seed, (threshold, accepted) in gated.items():
                for gap in (.04, .08):
                    run(f'model_s{seed}_t{threshold}_{flux}_gap{int(gap * 1000)}',
                        lambda s: merge([accepted[s['name']][flux]], gap))
                    run(f'model_s{seed}_t{threshold}_{flux}+rise10+high_gap{int(gap * 1000)}_refine',
                        lambda s: merge([accepted[s['name']][key] for key in (flux, 'rise10', 'high10')], gap,
                                        refine=(1,)))
                    for routes in (('rise10_abs50', 'high10'), ('rise10_abs50',), ('rise10',), ('high10',),
                                   ('rise10_strict', 'high10')):
                        run(f'model_s{seed}_t{threshold}_{flux}+{"+".join(routes)}_gap{int(gap * 1000)}_refine',
                            lambda s: merge([accepted[s['name']][key] for key in (flux, *routes)], gap,
                                            refine=(1,)))
    elif args.stage == 'combine':
        for flux, top, gap, high, refine in itertools.product(('flux5', 'flux8'), (10, 30), (.04, .08),
                                                              (False, True), (False, True)):
            streams = lambda s: [s[flux], s[f'rise{top}']] + ([s[f'high{top}']] if high else [])
            run(f'{flux}+rise{top}{"+high" if high else ""}_gap{int(gap * 1000)}{"_refine" if refine else ""}',
                lambda s: merge(streams(s), gap, refine=(1,) if refine else ()))
        for flux in ('flux5', 'flux8'):
            for gap in (.016, .04, .08):
                run(f'{flux}_only_gap{int(gap * 1000)}', lambda s: merge([s[flux]], gap))
    (args.out / f'{args.stage}_summary.json').write_text(json.dumps(variants, indent=2))
    with (args.out / f'{args.stage}_per_source.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_source[0]))
        writer.writeheader()
        writer.writerows(per_source)


if __name__ == '__main__':
    main()
