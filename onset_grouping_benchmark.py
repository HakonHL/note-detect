#!/usr/bin/env python3
"""Offline comparison of causal onset grouping rules, DSP-only and onset-NN-assisted.

Candidates: the historical spectral-flux detector (identical peaks to event_midi_prototype.detect_onsets) with its score.
Methods (all causal; emit_s is when the decision could be made):
  raw              every DSP candidate (16 ms refractory), emitted when the peak is confirmed
  first_<G>        first-wins: drop candidates within G ms after the last accepted one (80 = old merge)
  hold_<W>         score-aware: the first candidate opens a W ms window, the highest DSP score inside it is emitted
                   once the window has closed
  nn_veto          onset NN (saved threshold) accepts/rejects each candidate, no grouping; needs +96 ms audio
  nn_veto_hold_<W> NN veto, then hold_<W> on the accepted candidates
  nn_hold_<W>      hold_<W> window over all candidates, keep the highest NN probability if it passes threshold
Matching follows replay_onset_proposals.match: one-to-one, -30/+50 ms, slides through their arrival.
No training, no tuning of the NN; thresholds are the saved validation thresholds.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from event_midi_prototype import HOP, RATE, detect_onsets, event_features, spectral_frames
from replay_onset_proposals import confirmation_recordings

NN_RUN = Path('artifacts/onset_detector_pilot_20261110')
SEEDS = (42, 43, 44)
THRESHOLDS = (2., 3., 4., 5., 6., 8.)
FIRST_GAPS_MS = (32, 48, 64, 80)
HOLD_MS = (16, 24, 32, 48, 64)
NN_POST_S = .096
NEAR_BEFORE_S, NEAR_AFTER_S = .05, .15
CLOSE_PAIR_S = .12


def flux_scores(audio):
    levels = spectral_frames(audio)
    flux = np.maximum(np.diff(levels[:, :96], axis=0, prepend=levels[:1, :96]), 0).mean(1)
    scores = np.zeros(len(flux))
    for index in range(1, len(flux)):
        history = flux[max(0, index - 50):index]
        median = np.median(history)
        scale = max(float(np.median(np.abs(history - median))) * 1.4826, .002)
        scores[index] = (flux[index] - median) / scale
    return levels, scores


def candidates(levels, scores, threshold):
    """Same peak picking as detect_onsets, keeping the score: list of (onset_s, available_s, score)."""
    result = []
    for index in range(2, len(scores)):
        peak = index - 1
        if (scores[peak] >= threshold and scores[peak] > scores[peak - 1]
                and scores[peak] >= scores[index] and levels[peak, -1] > .3):
            onset = max(0., (peak + 1) * HOP / RATE - .012)
            if not result or onset - result[-1][0] >= .016:
                result.append((onset, (index + 1) * HOP / RATE, float(scores[peak])))
    return result


def first_wins(items, gap_s):
    kept = []
    for item in items:
        if not kept or item[0] - kept[-1][0] > gap_s:
            kept.append(item)
    return kept


def hold(items, window_s, key, ready):
    """Group candidates whose onset is within window_s of the group's first onset; emit the best by key."""
    emitted, index = [], 0
    while index < len(items):
        first = items[index]
        group = [item for item in items[index:] if item[0] <= first[0] + window_s]
        index += len(group)
        best = max(group, key=key)
        emitted.append((best, max(ready(first, window_s), ready(best, 0.))))
    return emitted


def methods(found, probabilities, nn_threshold):
    """Yield (method, [(onset_s, emit_s)]) for one recording, threshold and seed (seed None = DSP only)."""
    if probabilities is None:
        yield 'raw', [(c[0], c[1]) for c in found]
        for gap in FIRST_GAPS_MS:
            yield f'first_{gap}', [(c[0], c[1]) for c in first_wins(found, gap / 1000)]
        for window in HOLD_MS:
            picked = hold(found, window / 1000, key=lambda c: c[2], ready=lambda c, w: max(c[1], c[0] + w + .016))
            yield f'hold_{window}', [(c[0], emit) for c, emit in picked]
        return
    scored = [(*c, p) for c, p in zip(found, probabilities)]
    nn_ready = lambda c, w: max(c[1], c[0] + w + NN_POST_S)
    accepted = [c for c in scored if c[3] >= nn_threshold]
    yield 'nn_veto', [(c[0], nn_ready(c, 0.)) for c in accepted]
    for window in HOLD_MS:
        picked = hold(accepted, window / 1000, key=lambda c: c[2], ready=nn_ready)
        yield f'nn_veto_hold_{window}', [(c[0], emit) for c, emit in picked]
        picked = hold(scored, window / 1000, key=lambda c: c[3], ready=nn_ready)
        yield f'nn_hold_{window}', [(c[0], emit) for c, emit in picked if c[3] >= nn_threshold]


def hybrid(found, probabilities, window_s, bypass, nn_threshold):
    """hold window over all candidates; eligible = DSP score >= bypass or NN >= nn_threshold; emit best DSP score."""
    emitted, index = [], 0
    while index < len(found):
        first = found[index]
        size = sum(1 for c in found[index:] if c[0] <= first[0] + window_s)
        group = list(zip(found[index:index + size], probabilities[index:index + size]))
        index += size
        eligible = [(c, p) for c, p in group if c[2] >= bypass or p >= nn_threshold]
        if not eligible:
            continue
        best, _ = max(eligible, key=lambda item: item[0][2])
        close = max(first[0] + window_s + .016, best[1])
        # Only a bypassing top candidate can be decided before every member's NN context exists.
        top_bypasses = max(c[2] for c, _ in group) >= bypass
        emitted.append((best[0], close if top_bypasses else max(close, first[0] + window_s + NN_POST_S)))
    return emitted


def pair(times, events):
    """replay_onset_proposals.match, but returning {event index: proposal index}."""
    spans = sorted((float(e['onset_s']) - .03, float(e['end_s']) + .05, i) for i, e in enumerate(events))
    pairs = {}
    for position, time in enumerate(times):
        for start, stop, index in spans:
            if index not in pairs and start <= time <= stop:
                pairs[index] = position
                break
    return pairs


def evaluate(emitted, events, raw_hits):
    times = [onset for onset, _ in emitted]
    pairs = pair(times, events)
    used = set(pairs.values())
    extra = len(times) - len(used)
    near = sum(any(float(e['onset_s']) - NEAR_BEFORE_S <= time <= float(e['end_s']) + NEAR_AFTER_S for e in events)
               for position, time in enumerate(times) if position not in used)
    onsets = np.array([float(e['onset_s']) for e in events])
    close = {i for i in range(len(events))
             if len(onsets) > 1 and np.min(np.abs(np.delete(onsets, i) - onsets[i])) <= CLOSE_PAIR_S}
    return {'events': len(events), 'matched': len(pairs), 'extra': extra, 'extra_near': near, 'extra_far': extra - near,
            'by_technique': Counter(events[i]['technique'] for i in pairs),
            'close_matched': len(close & pairs.keys()), 'close_events': len(close),
            'lost_vs_raw': len(set(raw_hits) - set(pairs)),
            'abs_error_ms': [abs(times[p] - onsets[i]) * 1000 for i, p in pairs.items()],
            'latency_ms': [(emitted[p][1] - onsets[i]) * 1000 for i, p in pairs.items()]}


def nn_probabilities(recordings):
    """Probability per (source, onset sample) for every candidate at any threshold, all seeds."""
    import tensorflow as tf
    keys = sorted({(name, round(c[0] * RATE)) for name, audio, _, _, found in recordings
                   for items in found.values() for c in items if c[0] + NN_POST_S <= len(audio) / RATE})
    audio_by_name = {name: audio for name, audio, *_ in recordings}
    features = np.stack([event_features(audio_by_name[name], sample / RATE, 96) for name, sample in keys])
    training = json.loads((NN_RUN / 'scores.json').read_text())
    thresholds, result = {}, {}
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(NN_RUN / f'float_seed{seed}.keras', compile=False)
        logits = model.predict(features, batch_size=256, verbose=0).reshape(-1)
        result[seed] = dict(zip(keys, 1 / (1 + np.exp(-np.clip(logits, -80, 80)))))
        thresholds[str(seed)] = training['scores'][str(seed)]['selected_validation']['threshold']
    print(f'NN scored {len(keys)} candidates x {len(SEEDS)} seeds', flush=True)
    return result, thresholds


def summarize(rows):
    def pooled(key):
        return [value for row in rows for value in row[key]]
    total = Counter()
    for row in rows:
        total.update(row['by_technique'])
    latency, error = pooled('latency_ms'), pooled('abs_error_ms')
    return {'matched': sum(r['matched'] for r in rows), 'events': sum(r['events'] for r in rows),
            'extra': sum(r['extra'] for r in rows), 'extra_near': sum(r['extra_near'] for r in rows),
            'extra_far': sum(r['extra_far'] for r in rows),
            'close_matched': sum(r['close_matched'] for r in rows), 'close_events': sum(r['close_events'] for r in rows),
            'lost_vs_raw': sum(r['lost_vs_raw'] for r in rows), 'by_technique': dict(sorted(total.items())),
            'median_abs_error_ms': round(float(np.median(error)), 1) if error else None,
            'median_latency_ms': round(float(np.median(latency)), 1) if latency else None,
            'p90_latency_ms': round(float(np.percentile(latency, 90)), 1) if latency else None}


def review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if args.out.exists():
        raise ValueError(f'Refusing to overwrite review: {args.out}')
    with args.replay.with_suffix('.csv').open(newline='') as stream:
        cached = {(row['source'], round(float(row['onset_s']) * RATE)): row
                  for row in csv.DictReader(stream)
                  if float(row['dsp_threshold']) == 3. and int(row['seed']) == 42}
    report = json.loads(args.replay.read_text())
    hashes = {row['source']: row['audio_sha256'] for row in report['results']
              if row['dsp_threshold'] == 3.}
    import hashlib
    cases, totals = [], Counter()
    for name, audio, events, provenance in confirmation_recordings(False):
        if hashlib.sha256(audio.tobytes()).hexdigest() != hashes[name]:
            raise ValueError(f'Source changed: {name}')
        levels, scores = flux_scores(audio)
        found = candidates(levels, scores, 3.)
        dsp = dict(methods(found, None, None))['hold_48']
        usable = [candidate for candidate in found if candidate[0] + NN_POST_S <= len(audio) / RATE]
        probabilities = [float(cached[name, round(candidate[0] * RATE)]['probability'])
                         for candidate in usable]
        thresholds = {float(cached[name, round(candidate[0] * RATE)]['threshold']) for candidate in usable}
        if thresholds and thresholds != {.9}:
            raise ValueError(f'Unexpected saved threshold: {thresholds}')
        neural = dict(methods(usable, probabilities, .9))['nn_hold_48']
        dsp_pairs = pair([time for time, _ in dsp], events)
        nn_pairs = pair([time for time, _ in neural], events)
        nn_times = {round(time * RATE) for time, _ in neural}
        if events:
            totals.update(dsp_matched=len(dsp_pairs), nn_matched=len(nn_pairs),
                          dsp_extra=len(dsp) - len(dsp_pairs), nn_extra=len(neural) - len(nn_pairs))
        targets = [('lost_attack', float(events[index]['onset_s']), index)
                   for index in sorted(dsp_pairs.keys() - nn_pairs.keys())]
        targets += [('gained_attack', float(events[index]['onset_s']), index)
                    for index in sorted(nn_pairs.keys() - dsp_pairs.keys())]
        targets += [('removed_unmatched', time, None) for position, (time, _) in enumerate(dsp)
                    if position not in dsp_pairs.values() and round(time * RATE) not in nn_times]
        if args.problems:
            targets = []
            for index in sorted(dsp_pairs.keys() - nn_pairs.keys()):
                onset, end = float(events[index]['onset_s']), float(events[index]['end_s'])
                if not any(onset - .08 <= time <= end + .10 for time, _ in neural):
                    targets.append(('approved_attack_no_nn_output', onset, index))
            def far_from_labels(time):
                return all(not float(event['onset_s']) - .15 <= time <= float(event['end_s']) + .15
                           for event in events)
            if events:
                targets += [('suspected_extra_still_output', time, None) for time, _ in neural
                            if far_from_labels(time)]
                targets += [('suspected_extra_removed_by_nn', time, None) for time, _ in dsp
                            if far_from_labels(time) and not any(abs(time - other) <= .08 for other, _ in neural)]
            elif name == 'recordings/realchords/pickup/noise.mp3':
                targets += [('noise_recording_still_output', time, None) for time, _ in neural]
            limited = []
            for category in dict.fromkeys(target[0] for target in targets):
                subset = [target for target in targets if target[0] == category]
                limited.extend(subset[:2])
            targets = limited
        for category, center, event_index in targets:
            nearest = min(events, key=lambda event: abs(float(event['onset_s']) - center)) if events else None
            cases.append({'source': name, 'audio': audio, 'events': events, 'dsp': dsp, 'nn': neural,
                          'found': usable, 'probabilities': probabilities, 'center': center,
                          'category': category, 'event_index': event_index, 'provenance': provenance,
                          'technique': events[event_index]['technique'] if event_index is not None else '',
                          'nearest_event_s': float(nearest['onset_s']) if nearest else None})
    args.out.mkdir(parents=True)
    rows, images = [], []
    categories = (('approved_attack_no_nn_output', 'suspected_extra_still_output',
                   'suspected_extra_removed_by_nn', 'noise_recording_still_output') if args.problems else
                  ('lost_attack', 'gained_attack', 'removed_unmatched'))
    for category in categories:
        selected = [case for case in cases if case['category'] == category]
        for page_start in range(0, len(selected), 6):
            page = selected[page_start:page_start + 6]
            figure, axes = plt.subplots(len(page), 1, figsize=(16, 3.5 * len(page)), squeeze=False)
            for panel, case in enumerate(page):
                axis = axes[panel, 0]
                center, audio = case['center'], case['audio']
                start, stop = max(0., center - .5), min(len(audio) / RATE, center + .65)
                first, last = round(start * RATE), round(stop * RATE)
                segment = audio[first:last]
                gain = min(100., .8 / max(float(np.max(np.abs(segment))), 1e-6))
                axis.plot(np.arange(first, last) / RATE, segment * gain, color='#455a64', linewidth=.5)
                for event_index, event in enumerate(case['events']):
                    onset, end = float(event['onset_s']), float(event['end_s'])
                    if start <= onset <= stop:
                        axis.axvline(onset, color='#16834a', linestyle='--', linewidth=1.)
                        axis.text(onset, .9, f'R{event_index} {event["technique"]}', fontsize=8,
                                  rotation=90, va='top', color='#16834a')
                        if end > onset:
                            axis.axvspan(onset, min(end, stop), color='#16834a', alpha=.1)
                for label, items, height, color in (('DSP', case['dsp'], -1.1, '#176a9b'),
                                                    ('NN', case['nn'], -1.4, '#b33a20')):
                    times = [time for time, _ in items if start <= time <= stop]
                    axis.scatter(times, [height] * len(times), marker='|', s=200, color=color)
                    axis.text(start, height, label, fontsize=9, color=color, va='center')
                for candidate, probability in zip(case['found'], case['probabilities']):
                    time = candidate[0]
                    if start <= time <= stop:
                        axis.scatter([time], [-1.75], s=14, color='#333333')
                        axis.text(time, -1.8, f'{probability:.2f}', fontsize=7, ha='center', rotation=60)
                axis.set(xlim=(start, stop), ylim=(-2.2, 1.1), yticks=[], xlabel='Original recording time (s)')
                axis.grid(axis='x', alpha=.2)
                case_id = f'{category}_{page_start + panel:03d}'
                title = {'approved_attack_no_nn_output': 'APPROVED ATTACK - NO NEARBY NN OUTPUT',
                         'suspected_extra_still_output': 'SUSPECTED EXTRA - NN STILL OUTPUTS IT',
                         'suspected_extra_removed_by_nn': 'SUSPECTED EXTRA - NN REMOVES IT',
                         'noise_recording_still_output': 'NOISE RECORDING - NN STILL OUTPUTS EVENTS'}.get(category, category)
                axis.axvline(center, color='#111111', linestyle=':', linewidth=.8)
                axis.set_title(f'{case_id} | {title}\n{Path(case["source"]).name} | {center:.3f}s | '
                               f'{case["technique"] or "no approved event at focus"} | waveform gain {gain:.1f}x', fontsize=10)
                if args.problems:
                    import soundfile as sf
                    clip = segment * gain
                    for label, marks in (('approved', [float(event['onset_s']) for event in case['events']]),
                                         ('dsp', [time for time, _ in case['dsp']]),
                                         ('nn', [time for time, _ in case['nn']])):
                        beeps = np.zeros(len(clip), np.float32)
                        for time in marks:
                            offset = round(time * RATE) - first
                            if 0 <= offset < len(clip):
                                count = min(round(.02 * RATE), len(clip) - offset)
                                beeps[offset:offset + count] += .2 * np.hanning(count) * np.sin(
                                    2 * np.pi * 1200 * np.arange(count) / RATE)
                        sf.write(args.out / f'{case_id}_{label}.wav', np.column_stack([clip, beeps]),
                                 RATE, subtype='PCM_24')
                    sf.write(args.out / f'{case_id}_original.wav', clip, RATE, subtype='PCM_24')
                rows.append({key: case[key] for key in ('source', 'category', 'center', 'event_index',
                                                        'technique', 'nearest_event_s', 'provenance')} |
                            {'case_id': case_id, 'image': f'{category}_{page_start // 6:02d}.png'})
            figure.suptitle('DSP hold48 vs seed42 NN hold48 | threshold3 | green: approved events | '
                            'bottom numbers: NN probabilities (accept >=0.90)', fontsize=11)
            figure.tight_layout(rect=(0, .02, 1, .97))
            figure.text(.5, .005, 'Matching-based disagreements, not reviewed negatives. Missing NN markers may '
                        'reflect rejection OR selection of another peak. Timelines show onset, not emission time.',
                        ha='center', fontsize=8)
            filename = f'{category}_{page_start // 6:02d}.png'
            figure.savefig(args.out / filename, dpi=130)
            plt.close(figure)
            images.append(filename)
    with (args.out / 'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'index.json').write_text(json.dumps({'totals': dict(totals), 'images': images,
        'categories': dict(Counter(case['category'] for case in cases)),
        'limitations': 'Seed42 fixed saved threshold. Technique sources were NN training data. '
                        'Removed unmatched outputs are not verified false attacks; grouping may shift timestamps.'}, indent=2))
    print(json.dumps(dict(totals)), 'cases:', len(cases), 'images:', len(images), args.out.resolve())


def hybrid_sweep(args):
    recordings = []
    for name, audio, events, provenance in confirmation_recordings(False):
        levels, scores = flux_scores(audio)
        found = {threshold: candidates(levels, scores, threshold) for threshold in (2., 3., 4.)}
        recordings.append((name, audio, events, provenance, found))
    probabilities, nn_thresholds = nn_probabilities(recordings)
    results = []
    for threshold in (2., 3., 4.):
        configs = [('dsp_hold_48', None, float('inf'), None)]
        for seed in SEEDS:
            for nn_threshold in (.3, .5, .7, .8, .9):
                for bypass in (5., 6., 8., 10., 12., 15., float('inf')):
                    if bypass > threshold:
                        configs.append(('hybrid', seed, bypass, nn_threshold))
        for method, seed, bypass, nn_threshold in configs:
            labelled, noise_extra, noise_s = [], 0, 0.
            for name, audio, events, provenance, found in recordings:
                duration = len(audio) / RATE
                if seed is None:
                    emitted = [(c[0], emit) for c, emit in hold(found[threshold], .048, key=lambda c: c[2],
                                                                ready=lambda c, w: max(c[1], c[0] + w + .016))]
                else:
                    items = [c for c in found[threshold] if c[0] + NN_POST_S <= duration]
                    scores = [probabilities[seed][(name, round(c[0] * RATE))] for c in items]
                    emitted = hybrid(items, scores, .048, bypass, nn_threshold)
                if events:
                    labelled.append(evaluate(emitted, events, pair([c[0] for c in found[threshold]], events)))
                else:
                    noise_extra += len(emitted)
                    noise_s += duration
            results.append({'dsp_threshold': threshold, 'seed': seed or 'dsp', 'method': method,
                            'bypass': 'never' if bypass == float('inf') else bypass, 'nn_threshold': nn_threshold,
                            **summarize(labelled), 'noise_extra_per_min': round(noise_extra / (noise_s / 60), 1)})
    args.out.mkdir(parents=True, exist_ok=False)
    fields = ['dsp_threshold', 'seed', 'method', 'bypass', 'nn_threshold', 'matched', 'events', 'extra',
              'extra_near', 'extra_far', 'close_matched', 'close_events', 'median_abs_error_ms',
              'median_latency_ms', 'p90_latency_ms', 'noise_extra_per_min', 'by_technique']
    with (args.out / 'hybrid.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**row, 'by_technique': ' '.join(f'{k}={v}' for k, v in row['by_technique'].items())}
                         for row in results)
    (args.out / 'hybrid.json').write_text(json.dumps({'nn_saved_thresholds': nn_thresholds, 'results': results,
        'rule': hybrid.__doc__, 'window_ms': 48,
        'limitations': 'Development data; technique recordings trained the NN. Settings need fresh recordings.'},
        indent=2, default=str))
    print(f'Saved {(args.out / "hybrid.csv").resolve()} ({len(results)} configurations)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_grouping_benchmark_20261111'))
    parser.add_argument('--review', action='store_true')
    parser.add_argument('--problems', action='store_true', help='curated problem diagrams and listening clips')
    parser.add_argument('--hybrid', action='store_true', help='DSP-bypass / NN-confirm threshold sweep')
    parser.add_argument('--replay', type=Path, default=Path('artifacts/onset_confirmer_replay_20261110.json'))
    args = parser.parse_args()
    if args.hybrid:
        return hybrid_sweep(args)
    if args.review:
        return review(args)
    args.out.mkdir(parents=True, exist_ok=True)

    recordings = []
    for name, audio, events, provenance in confirmation_recordings(False):
        levels, scores = flux_scores(audio)
        found = {threshold: candidates(levels, scores, threshold) for threshold in THRESHOLDS}
        for threshold in (3., 8.):
            reference = detect_onsets(audio, threshold)
            if [(round(a, 9), round(b, 9)) for a, b, _ in found[threshold]] != \
                    [(round(a, 9), round(b, 9)) for a, b in reference]:
                raise ValueError(f'Candidate picking differs from detect_onsets: {name} @ {threshold}')
        recordings.append((name, audio, events, provenance, found))
        print(f'{Path(name).name}: {len(events)} events, candidates ' +
              ' '.join(f'T{t:g}={len(found[t])}' for t in THRESHOLDS), flush=True)
    probabilities, nn_thresholds = nn_probabilities(recordings)

    results = []
    for threshold in THRESHOLDS:
        for seed in (None, *SEEDS):
            per_method = {}
            for name, audio, events, provenance, found in recordings:
                items = found[threshold]
                duration = len(audio) / RATE
                if seed is None:
                    scores = None
                else:
                    # Candidates whose +96 ms context runs past the end cannot be confirmed.
                    items = [c for c in items if c[0] + NN_POST_S <= duration]
                    scores = [probabilities[seed][(name, round(c[0] * RATE))] for c in items]
                raw_hits = pair([c[0] for c in found[threshold]], events)
                for method, emitted in methods(items, scores, nn_thresholds[str(seed)] if seed else None):
                    entry = per_method.setdefault(method, {'labelled': [], 'noise_extra': 0, 'noise_s': 0.})
                    if events:
                        entry['labelled'].append(evaluate(emitted, events, raw_hits))
                    else:
                        entry['noise_extra'] += len(emitted)
                        entry['noise_s'] += duration
            for method, entry in per_method.items():
                results.append({'dsp_threshold': threshold, 'seed': seed, 'method': method,
                                **summarize(entry['labelled']),
                                'noise_extra_per_min': round(entry['noise_extra'] / (entry['noise_s'] / 60), 1)})

    (args.out / 'results.json').write_text(json.dumps({
        'sources': [{'source': name, 'provenance': provenance, 'events': len(events), 'duration_s': len(audio) / RATE}
                    for name, audio, events, provenance, _ in recordings],
        'nn_run': str(NN_RUN), 'nn_thresholds': nn_thresholds,
        'policy': __doc__, 'results': results,
        'limitations': 'Technique recordings trained the onset NN and are the only labelled technique data; '
                       'the reference is a reused development file. Settings chosen here need fresh labelled '
                       'recordings before any claim. Host float NN on original audio, not PCM1808 capture.'}, indent=2))
    fields = ['dsp_threshold', 'seed', 'method', 'matched', 'events', 'extra', 'extra_near', 'extra_far',
              'close_matched', 'close_events', 'lost_vs_raw', 'median_abs_error_ms', 'median_latency_ms',
              'p90_latency_ms', 'noise_extra_per_min', 'by_technique']
    with (args.out / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**row, 'seed': row['seed'] or 'dsp',
                          'by_technique': ' '.join(f'{k}={v}' for k, v in row['by_technique'].items())}
                         for row in results)
    print(f'Saved {(args.out / "results.csv").resolve()}')


if __name__ == '__main__':
    main()
