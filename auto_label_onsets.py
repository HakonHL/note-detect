#!/usr/bin/env python3
"""Strict-margin automatic onset labelling: calibration, dataset builds and borderline review packs.

Zones per recording: strict detections -> positives; normal-only detections -> borderline (excluded from training,
saved for review); no detection even with loosened settings -> negatives; everything else ignored.
"""

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from onset_grouping_benchmark import pair
from prepare_onset_label_review import (beating_ripple, combined_onset_candidates, legato_candidates,
                                        refine_onset_times, valley_rise_candidates)
from prepare_onset_training_data import RATE, audio_window, digest, rows, write_rows
from preview_negative_onsets import context, load_source

ROOT = Path('artifacts/auto_label_dryrun_20261114')
BASELINE = Path('artifacts/onset_no_slides_data_20261113')
NATURAL = 'recordings/onset2.zip!onset2/natural.wav'
QUIET = 'recordings/onset2.zip!onset2/quietnoise.wav'
RINGMUTE = 'recordings/onset2.zip!onset2/ringmute.wav'
KNOWN_FALSE = {RINGMUTE: (16.058, 63.896, 101.562), 'recordings/onset2.zip!onset2/updownstrums.wav': (44.902,)}
STRICT = {'rise_db': 9., 'top_dbfs': -35., 'high_extra_db': 3., 'routes': ('broad', 'high'), 'min_time_s': .15}
# 2026-11-16: user review of new2 borderline (B001-B047) plus earlier hand labels supported a modest relaxation.
RELAXED = {'rise_db': 8., 'top_dbfs': -35., 'high_extra_db': 3., 'routes': ('broad', 'high'), 'min_time_s': .15,
           'legato_novelty': 8., 'legato_top_dbfs': -30.}
NEG_BEFORE_S, NEG_AFTER_S, NEG_STEP_S = .25, .2, .25


def analyze(mono, rate):
    """Normal labeller detections with route and margins (mirrors combined_onset_candidates), plus loose times."""
    broad_all = valley_rise_candidates(mono, rate)
    broad = [(time, rise) for time, rise in broad_all if not beating_ripple(mono, rate, time, rise)]
    highpassed = sosfiltfilt(butter(4, 3000., 'highpass', fs=rate, output='sos'), mono)
    window = round(.01 * rate)

    def after_db(signal, time):
        first = round(time * rate) + 2 * window
        return 10 * np.log10(max(float(np.mean(signal[first:first + 3 * window]**2)), 1e-14))
    items = [{'time': time, 'route': 'broad', 'strength': rise} for time, rise in broad]
    for time, rise in valley_rise_candidates(highpassed, rate, min_rise_db=9., slow_rise_db=9., floor_db=-13.):
        if all(abs(time - other) >= .08 for other, _ in broad):
            brightness = after_db(highpassed, time) - after_db(mono, time)
            if brightness >= -22.:
                items.append({'time': time, 'route': 'high', 'strength': rise, 'brightness': brightness})
    picks = sorted(item['time'] for item in items)
    items += [{'time': time, 'route': 'legato', 'strength': novelty}
              for time, novelty in legato_candidates(mono, rate, picks)]
    level = 10 * np.log10(np.maximum(uniform_filter1d(mono.astype(np.float64)**2, window), 1e-14))

    def median_db(first_s, last_s):
        section = level[max(0, round(first_s * rate)):max(1, round(last_s * rate))]
        return float(np.median(section)) if len(section) else float(level[-1])
    kept = []
    for item in items:
        item['post_pre_db'] = median_db(item['time'] + .05, item['time'] + .15) - median_db(item['time'] - .1, item['time'])
        item['top_dbfs'] = float(level[max(0, round((item['time'] - .01) * rate)):round((item['time'] + .05) * rate) + 1].max())
        if item['post_pre_db'] >= -12.:
            kept.append(item)
    kept.sort(key=lambda item: item['time'])
    attacks = {time for time, _ in broad_all}
    for item, refined in zip(kept, refine_onset_times(mono, rate, [item['time'] for item in kept]) if kept else []):
        item['raw_time'] = item['time']
        item['time'] = item['time'] if item['time'] in attacks else refined
    loose = [time for time, _ in valley_rise_candidates(mono, rate, min_rise_db=3., slope_db=3., slow_rise_db=4.5,
                                                         floor_db=-50.)]
    loose += [time for time, _ in valley_rise_candidates(highpassed, rate, min_rise_db=4.5, slow_rise_db=4.5,
                                                         floor_db=-30.)]
    loose += [time for time, _ in legato_candidates(mono, rate, [], novelty_db=2., level_floor_db=-40.,
                                                    max_decay_db=20.)]
    return sorted(kept, key=lambda item: item['time']), sorted(loose + [item['time'] for item in kept])


def strict(item, settings=STRICT):
    # Near the file start the valley search has no history and times run early.
    if item['time'] < settings.get('min_time_s', .15):
        return False
    if item['route'] == 'legato':
        return ('legato_novelty' in settings and item['strength'] >= settings['legato_novelty']
                and item['top_dbfs'] >= settings['legato_top_dbfs'])
    if item['route'] not in settings['routes'] or item['top_dbfs'] < settings['top_dbfs']:
        return False
    extra = settings['high_extra_db'] if item['route'] == 'high' else 0.
    return item['strength'] >= settings['rise_db'] + extra


def negatives(loose, duration, count):
    grid = np.arange(.3, duration - .3, NEG_STEP_S)
    loose = np.array(loose)
    safe = [float(center) for center in grid
            if not len(loose) or not np.any((loose >= center - NEG_BEFORE_S) & (loose <= center + NEG_AFTER_S))]
    if len(safe) > count:
        safe = [safe[index] for index in np.linspace(0, len(safe) - 1, count).round().astype(int)]
    return safe


def features(args):
    out = ROOT / 'features.pkl'
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    baseline = rows(BASELINE / 'examples.csv')
    hand = defaultdict(list)
    meta = {}
    for row in baseline:
        if row['split'] == 'train':
            meta[row['source_id']] = (row['source_sha256'], row['group'])
            if row['label'] == '1':
                hand[row['source_id']].append(float(row['center_s']))
    ambiguous = defaultdict(list)
    for row in rows('artifacts/onset_combined_data_v3_20261110/events.csv'):
        if row['accepted'] == 'False':
            ambiguous[row['source_id']].append(float(row['onset_s']))
    result = []
    for number, (source_id, (source_hash, group)) in enumerate(sorted(meta.items())):
        mono, rate, actual = load_source(source_id)
        if actual != source_hash:
            raise ValueError(f'Source changed: {source_id}')
        detections, loose = analyze(mono, rate)
        if number % 25 == 0 or source_id.startswith('recordings/onset'):
            expected = combined_onset_candidates(mono, rate)
            got = [(item['time'], item['strength']) for item in detections]
            if [round(time, 9) for time, _ in expected] != [round(time, 9) for time, _ in got]:
                raise ValueError(f'Labeller reconstruction differs from combined_onset_candidates: {source_id}')
        result.append({'source_id': source_id, 'source_sha256': source_hash, 'group': group,
                       'duration': len(mono) / rate, 'detections': detections, 'loose': loose,
                       'hand': sorted(hand[source_id]), 'ambiguous': ambiguous[source_id],
                       'known_false': KNOWN_FALSE.get(source_id, ())})
        print(f'{number + 1}/{len(meta)} {source_id}: {len(detections)} detections, {len(loose)} loose', flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(result))


def classify(source, times):
    """Per detection: hand_positive / known_false / ambiguous / unlabeled."""
    events = [{'onset_s': time, 'end_s': time} for time in source['hand']]
    matched = set(pair(times, events).values())
    labels = []
    for index, time in enumerate(times):
        if index in matched:
            labels.append('hand_positive')
        elif source['source_id'] == QUIET or any(abs(time - other) <= .05 for other in source['known_false']):
            labels.append('known_false')
        elif any(abs(time - other) <= .05 for other in source['ambiguous']):
            labels.append('ambiguous')
        elif source['source_id'] == RINGMUTE:
            labels.append('unreviewed')
        else:
            labels.append('unmatched')
    return labels


def calibrate(args):
    sources = [source for source in pickle.loads((ROOT / 'features.pkl').read_bytes())
               if source['source_id'] != NATURAL]
    hand_total = sum(len(source['hand']) for source in sources)
    normal = Counter()
    for source in sources:
        normal.update(classify(source, [item['time'] for item in source['detections']]))
    print('hand positives', hand_total, 'normal detections', dict(normal))
    print(f'{"routes":12s} {"rise":>5s} {"top":>5s} {"yield":>7s} {"unmatched":>9s} {"known_false":>11s} '
          f'{"ambiguous":>9s} {"ringmute":>8s}')
    report = []
    for routes in (('broad',), ('broad', 'high')):
        for rise in (6., 9., 12., 15., 18.):
            for top in (-60., -50., -45., -40., -35., -30.):
                settings = {'rise_db': rise, 'top_dbfs': top, 'high_extra_db': 3., 'routes': routes}
                counts = Counter()
                for source in sources:
                    chosen = [item['time'] for item in source['detections'] if strict(item, settings)]
                    counts.update(classify(source, chosen))
                entry = {'routes': '+'.join(routes), 'rise_db': rise, 'top_dbfs': top,
                         'yield': round(counts['hand_positive'] / hand_total, 3), **counts}
                report.append(entry)
                print(f'{entry["routes"]:12s} {rise:5.0f} {top:5.0f} {entry["yield"]:7.3f} {counts["unmatched"]:9d} '
                      f'{counts["known_false"]:11d} {counts["ambiguous"]:9d} {counts["unreviewed"]:8d}')
    unsafe = total = 0
    for source in sources:
        count = max(sum(strict(item) for item in source['detections']), int(source['duration'] / 2))
        centers = negatives(source['loose'], source['duration'], count)
        total += len(centers)
        unsafe += sum(any(-.15 <= center - hand <= .2 for hand in source['hand']) for center in centers)
    print(f'negatives {total}, within -150..+200 ms of a hand onset: {unsafe}')
    (ROOT / 'calibration.json').write_text(json.dumps({'grid': report, 'negatives': total,
                                                       'negatives_near_hand_onsets': unsafe}, indent=2))


def build(args):
    sources = pickle.loads((ROOT / 'features.pkl').read_bytes())
    baseline = rows(BASELINE / 'examples.csv')
    with np.load(BASELINE / 'windows.npz', allow_pickle=False) as saved:
        baseline_audio = saved['audio']
    scraping = Path('artifacts/scraping_negative_crops_20261114_v2')
    with np.load(scraping / 'windows.npz', allow_pickle=False) as saved:
        scraping_audio = saved['audio']
    validation = [(row, baseline_audio[index]) for index, row in enumerate(baseline) if row['split'] == 'validation']
    reviewed_negatives = [(row, baseline_audio[index]) for index, row in enumerate(baseline)
                          if row['split'] == 'train' and row['label'] == '0']
    reviewed_negatives += [(row | {'group': 'recorded_mixed_noise:noise.mp3'}, scraping_audio[index])
                           for index, row in enumerate(rows(scraping / 'examples.csv'))]
    hand = [(row, baseline_audio[index]) for index, row in enumerate(baseline)
            if row['split'] == 'train' and row['label'] == '1' and row['source_id'] != NATURAL]
    auto, confirmed, borderline = [], [], []
    for source in sources:
        if source['source_id'] == NATURAL:
            continue
        mono, rate, actual = load_source(source['source_id'])
        if actual != source['source_sha256']:
            raise ValueError(f'Source changed: {source["source_id"]}')
        audio = resample_poly(mono, RATE, rate).astype(np.float32)
        common = {'source_id': source['source_id'], 'source_sha256': actual, 'group': source['group'],
                  'split': 'train'}
        chosen = [item for item in source['detections'] if strict(item)]
        for item in chosen:
            auto.append((common | {'center_s': item['time'], 'label': '1', 'category': f'auto_{item["route"]}',
                                   'status': 'auto_strict_positive'}, audio_window(audio, item['time'])))
        count = max(len(chosen), int(source['duration'] / 2))
        for center in negatives(source['loose'], source['duration'], count):
            auto.append((common | {'center_s': center, 'label': '0', 'category': 'auto_no_detection',
                                   'status': 'auto_negative'}, audio_window(audio, center)))
        rest = [item for item in source['detections'] if not strict(item)]
        for item, status in zip(rest, classify(source, [item['time'] for item in rest])):
            borderline.append({'source_id': source['source_id'], 'time_s': round(item['time'], 4),
                               'route': item['route'], 'strength': round(item['strength'], 2),
                               'top_dbfs': round(item['top_dbfs'], 1), 'hand_status': status})
            if status == 'hand_positive' and .1 <= item['time'] <= source['duration'] - .096:
                confirmed.append((common | {'center_s': item['time'], 'label': '1',
                                            'category': f'borderline_{item["route"]}',
                                            'status': 'borderline_hand_confirmed'}, audio_window(audio, item['time'])))
        print('built', source['source_id'], flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    write_rows(ROOT / 'borderline.csv', borderline)
    variants = {'A_hand': hand + reviewed_negatives,
                'B_auto': auto, 'C_auto_reviewed_negatives': auto + reviewed_negatives,
                'D_auto_reviewed_negatives_confirmed_borderline': auto + reviewed_negatives + confirmed}
    for name, examples in variants.items():
        out = ROOT / name
        if out.exists():
            raise ValueError(f'Refusing to overwrite {out}')
        seen, records, windows = set(), [], []
        for row, window in examples + validation:
            key = (row['source_sha256'], round(float(row['center_s']) * RATE))
            if key in seen:
                continue
            seen.add(key)
            records.append({'example_id': len(records), **{field: row[field] for field in (
                'source_id', 'source_sha256', 'group', 'split', 'center_s', 'label', 'category', 'status')}})
            windows.append(window)
        groups = defaultdict(set)
        for row in records:
            groups[row['group']].add(row['split'])
        if any(len(splits) > 1 for splits in groups.values()):
            raise ValueError(f'Group leakage in {name}')
        out.mkdir(parents=True)
        write_rows(out / 'examples.csv', records)
        np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                            labels=np.array([int(row['label']) for row in records], np.int8),
                            split=np.array([row['split'] for row in records]), sample_rate=RATE)
        counts = Counter(f'{row["split"]}/{row["label"]}' for row in records)
        (out / 'manifest.json').write_text(json.dumps({
            'variant': name, 'examples_by_split_label': counts, 'strict': STRICT,
            'limitations': 'Auto-label dry run on development recordings; labeller heuristics were tuned on '
                           'several of these recordings. Natural held out from labelling and training.'}, indent=2))
        print(name, dict(counts), flush=True)
    print('borderline', dict(Counter(row['hand_status'] for row in borderline)))


def natural_check(args):
    source = next(item for item in pickle.loads((ROOT / 'features.pkl').read_bytes()) if item['source_id'] == NATURAL)
    events = [{'onset_s': time, 'end_s': time} for time in source['hand']]
    for name, items in (('normal', source['detections']),
                        ('strict', [item for item in source['detections'] if strict(item)])):
        times = [item['time'] for item in items]
        matched = len(pair(times, events))
        print(f'natural {name}: {len(times)} detections, {matched}/{len(events)} hand onsets, '
              f'{len(times) - matched} unmatched')
    loose = negatives(source['loose'], source['duration'], int(source['duration'] / 2))
    print('natural auto negatives', len(loose), 'near hand onsets',
          sum(any(-.15 <= center - hand <= .2 for hand in source['hand']) for center in loose))


def evaluate(args):
    """Held-out continuous replay: flux8 + rise + high-band proposals gated by each variant's models, merge80."""
    from scipy.signal import sosfilt
    from simulate_device_onsets import HOP_S, proposals
    from stream_onset_experiments import (bright, causal_level, decaying_peak, evaluate as score, load, merge,
                                          model_gate, rise_candidates)
    wanted = {'onset2/natural.wav': 'held_out_natural', 'recordings/realchords/pickup_long/referenceTrack.wav':
              'held_out_reference', 'onset/Slide5-7.wav': 'held_out_slides'}
    sources = [source for source in load(Path('artifacts/dsp_stream_experiments_20261113/sources.pkl'), None)
               if source['name'] in wanted]
    for source in sources:
        audio = source['audio']
        source['duration'] = len(audio) / RATE
        level, high = causal_level(audio), sosfilt(butter(4, 3000, 'highpass', fs=RATE, output='sos'), audio)
        high_level = causal_level(high)
        source['flux8'] = [(onset * HOP_S, frame * HOP_S, value)
                           for onset, frame, value in proposals(source['flux'], source['audible'], 8.)]
        source['rise10_abs50'] = rise_candidates(level, decaying_peak(level, 10), 10, (10, 30), abs_floor=-50.)
        source['high10'] = bright(audio, high, rise_candidates(high_level, decaying_peak(high_level, 10), 10,
                                                               (10, 30), min_rise=9., floor_db=-13.,
                                                               abs_floor=-75.), -22.)
    routes = ('flux8', 'rise10_abs50', 'high10')
    results = {}
    for variant in sorted(path.name[len('models_'):] for path in Path(args.root).glob('models_*')):
        gated = model_gate(sources, routes, run_dir=Path(args.root) / f'models_{variant}')
        for seed, (_, accepted) in gated.items():
            for source in sources:
                emitted = merge([accepted[source['name']][route] for route in routes], .08, refine=(1,))
                result = score(emitted, source['events'], source['duration'])
                results.setdefault(variant, {}).setdefault(wanted[source['name']], []).append(
                    (result['matched'], result['events'], result['extra']))
        line = ' | '.join(f'{name}: ' + ' '.join(f'{m}/{e}+{x}' for m, e, x in values)
                          for name, values in results[variant].items())
        print(f'{variant:48s} {line}', flush=True)
    (Path(args.root) / 'evaluation.json').write_text(json.dumps(results, indent=2))


def label_archive(args):
    """Auto-label every WAV in an archive: strict positives, safe negatives, borderline review pack."""
    out = Path(args.out)
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    archive = Path(args.archive)
    settings = RELAXED if args.relaxed else STRICT
    reviewed = defaultdict(list)
    if args.feedback:
        feedback = json.loads(Path(args.feedback).read_text())
        for row in rows(Path(feedback['preview_file']).parent / 'review.csv'):
            if int(row['preview_beep_s']) <= feedback['reviewed_through_beep_s']:
                reviewed[row['source_id']].append(float(row['time_s']))
    with ZipFile(archive) as stream:
        members = sorted(name for name in stream.namelist() if name.lower().endswith('.wav'))
    records, windows, borderline, summary = [], [], [], {}
    for member in members:
        source_id = f'{archive}!{member}'
        mono, rate, source_hash = load_source(source_id)
        detections, loose = analyze(mono, rate)
        if detections != combined_check(mono, rate, detections):
            raise ValueError(f'Labeller reconstruction differs: {member}')
        audio = resample_poly(mono, RATE, rate).astype(np.float32)
        duration = len(mono) / rate
        common = {'source_id': source_id, 'source_sha256': source_hash, 'group': f'{archive.stem}:{member}',
                  'split': 'train'}
        chosen = [item for item in detections if strict(item, settings) and item['time'] <= duration - .096
                  and all(abs(item['time'] - other) > .001 for other in reviewed[source_id])]
        for item in chosen:
            records.append(common | {'center_s': item['time'], 'label': '1', 'category': f'auto_{item["route"]}',
                                     'status': 'auto_strict_positive'})
            windows.append(audio_window(audio, item['time']))
        centers = negatives(loose, duration, max(len(chosen), int(duration / 2)))
        for center in centers:
            records.append(common | {'center_s': center, 'label': '0', 'category': 'auto_no_detection',
                                     'status': 'auto_negative'})
            windows.append(audio_window(audio, center))
        rest = [item for item in detections if not strict(item, settings)]
        borderline += [{'source_id': source_id, 'source_sha256': source_hash, 'time_s': round(item['time'], 4),
                        'route': item['route'], 'strength': round(item['strength'], 2),
                        'top_dbfs': round(item['top_dbfs'], 1), 'hand_status': 'unreviewed'} for item in rest]
        summary[member] = {'duration_s': round(duration, 2), 'normal_detections': len(detections),
                           'strict_positives': len(chosen), 'borderline': len(rest), 'negatives': len(centers),
                           'borderline_routes': dict(Counter(item['route'] for item in rest)),
                           'strict_top_dbfs_median': round(float(np.median([item['top_dbfs'] for item in chosen])), 1)
                           if chosen else None}
        print(member, summary[member], flush=True)
    out.mkdir(parents=True)
    for index, record in enumerate(records):
        record['example_id'] = index
    write_rows(out / 'examples.csv', records)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([int(row['label']) for row in records], np.int8),
                        split=np.array([row['split'] for row in records]), sample_rate=RATE)
    write_rows(out / 'borderline.csv', borderline)
    (out / 'manifest.json').write_text(json.dumps({
        'archive': str(archive), 'archive_sha256': digest(archive.read_bytes()), 'strict': settings,
        'reviewed_candidates_excluded': sum(map(len, reviewed.values())),
        'negative_rule': f'0.25 s grid, no loose detection in -{NEG_BEFORE_S}..+{NEG_AFTER_S} s',
        'summary': summary, 'labels': 'Automatic, not hand reviewed. Borderline excluded from training.'}, indent=2))


def combined_check(mono, rate, detections):
    expected = combined_onset_candidates(mono, rate)
    if [round(time, 9) for time, _ in expected] != [round(item['time'], 9) for item in detections]:
        return None
    return detections


def merge_sets(args):
    """Concatenate dataset directories into a new training set; validation rows come from the first."""
    out = Path(args.out)
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    records, windows = [], []
    for directory in map(Path, args.inputs):
        with np.load(directory / 'windows.npz', allow_pickle=False) as saved:
            audio = saved['audio']
        for row, window in zip(rows(directory / 'examples.csv'), audio):
            if row['split'] == 'validation' and directory != Path(args.inputs[0]):
                continue
            records.append({'example_id': len(records), **{field: row[field] for field in (
                'source_id', 'source_sha256', 'group', 'split', 'center_s', 'label', 'category', 'status')}})
            windows.append(window)
    out.mkdir(parents=True)
    write_rows(out / 'examples.csv', records)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([int(row['label']) for row in records], np.int8),
                        split=np.array([row['split'] for row in records]), sample_rate=RATE)
    counts = Counter(f'{row["split"]}/{row["label"]}' for row in records)
    (out / 'manifest.json').write_text(json.dumps({'inputs': args.inputs, 'examples_by_split_label': counts,
                                                   'limitations': 'Mixed hand and automatic labels.'}, indent=2))
    print(out, dict(counts))


def approve(args):
    """Export user-reviewed borderline detections listed in a feedback JSON as a labelled supplement."""
    out, feedback_path = Path(args.out), Path(args.feedback)
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    feedback = json.loads(feedback_path.read_text())
    review = {int(row['preview_beep_s']): row for row in rows(Path(args.root) / 'borderline_review' / 'review.csv')}
    records, windows, cache = [], [], {}
    for label, key, status in (('1', 'positive_beeps_s', 'reviewed_positive'),
                               ('0', 'negative_beeps_s', 'reviewed_negative')):
        for beep in feedback[key]:
            row = review[beep]
            if row['source_id'] not in cache:
                mono, rate, source_hash = load_source(row['source_id'])
                cache[row['source_id']] = (resample_poly(mono, RATE, rate).astype(np.float32), source_hash)
            audio, source_hash = cache[row['source_id']]
            center = float(row['time_s'])
            if source_hash != row['source_sha256'] or not .1 <= center <= len(audio) / RATE - .096:
                raise ValueError(f'Invalid reviewed crop: {row["review_id"]}')
            archive, member = row['source_id'].split('!', 1)
            records.append({'example_id': len(records), 'source_id': row['source_id'], 'source_sha256': source_hash,
                            'group': f'{Path(archive).stem}:{member}', 'split': 'train', 'center_s': center,
                            'label': label, 'category': f'borderline_{row["route"]}', 'status': status,
                            'review_id': row['review_id']})
            windows.append(audio_window(audio, center))
    out.mkdir(parents=True)
    write_rows(out / 'examples.csv', records)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([int(row['label']) for row in records], np.int8),
                        split=np.array([row['split'] for row in records]), sample_rate=RATE)
    counts = Counter(f'{row["split"]}/{row["label"]}' for row in records)
    (out / 'manifest.json').write_text(json.dumps({
        'feedback': str(feedback_path), 'feedback_sha256': digest(feedback_path.read_bytes()),
        'examples_by_split_label': counts, 'review_ids': [row['review_id'] for row in records],
        'labels': 'User-reviewed borderline detections; uncertain and unlisted candidates excluded.'}, indent=2))
    print(out, dict(counts))


def expand_validation(args):
    """Replace validation rows with all historical validation + reserved_test crops (manual positives, guarded sustains)."""
    out, source = Path(args.out), Path(args.inputs[0])
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    v3 = Path('artifacts/onset_combined_data_v3_20261110')
    records, windows = [], []
    with np.load(source / 'windows.npz', allow_pickle=False) as saved:
        audio = saved['audio']
    for row, window in zip(rows(source / 'examples.csv'), audio):
        if row['split'] == 'train':
            records.append(row)
            windows.append(window)
    with np.load(v3 / 'windows.npz', allow_pickle=False) as saved:
        audio = saved['audio']
    for row, window in zip(rows(v3 / 'examples.csv'), audio):
        if row['split'] in ('validation', 'reserved_test'):
            records.append(row | {'split': 'validation', 'status': f'{row["status"]}_from_{row["split"]}'})
            windows.append(window)
    groups = defaultdict(set)
    for row in records:
        groups[row['group']].add(row['split'])
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError('Group leakage between train and expanded validation')
    records = [{'example_id': index, **{field: row[field] for field in (
        'source_id', 'source_sha256', 'group', 'split', 'center_s', 'label', 'category', 'status')}}
        for index, row in enumerate(records)]
    out.mkdir(parents=True)
    write_rows(out / 'examples.csv', records)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([int(row['label']) for row in records], np.int8),
                        split=np.array([row['split'] for row in records]), sample_rate=RATE)
    counts = Counter(f'{row["split"]}/{row["label"]}' for row in records)
    (out / 'manifest.json').write_text(json.dumps({
        'train_from': str(source), 'examples_by_split_label': counts,
        'validation': '160 historical validation + 1003 reserved_test crops from onset_combined_data_v3_20261110; '
                      'positives manually accepted, negatives guarded sustains not individually audited. '
                      'Reserved pool is no longer an untouched test set.',
        'limitations': 'Validation crops are isolated-note recordings on the same guitar; not continuous playing.'},
        indent=2))
    print(out, dict(counts))


def pack(args):
    """Two-second-context beep montage of unresolved borderline detections (normal threshold, not strict)."""
    out = Path(args.root) / 'borderline_review'
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    candidates = [row for row in rows(Path(args.root) / 'borderline.csv')
                  if row['hand_status'] in ('unmatched', 'unreviewed') and float(row['time_s']) >= .15]
    beep = .3 * np.hanning(400) * np.sin(2 * np.pi * 1200 * np.arange(400) / RATE)
    out.mkdir(parents=True)
    records, cache = [], {}
    with sf.SoundFile(out / 'borderline_with_context.wav', 'w', samplerate=RATE, channels=2,
                      subtype='PCM_24') as stream:
        for index, row in enumerate(candidates):
            if row['source_id'] not in cache:
                mono, rate, source_hash = load_source(row['source_id'])
                audio = resample_poly(mono, RATE, rate).astype(np.float32)
                cache[row['source_id']] = (audio, source_hash,
                                           min(100., .8 / max(float(np.max(np.abs(audio))), 1e-12)))
            audio, source_hash, gain = cache[row['source_id']]
            segment, before, after = context(audio, float(row['time_s']))
            stereo = np.zeros((2 * RATE, 2), np.float32)
            stereo[:, 0] = segment * gain
            stereo[RATE:RATE + len(beep), 1] = beep
            stream.write(stereo)
            records.append({'review_id': f'B{index + 1:03d}', 'preview_beep_s': 2 * index + 1, **row,
                            'source_sha256': source_hash, 'review_gain': round(gain, 3),
                            'padded_before_s': before, 'padded_after_s': after,
                            'label': '', 'status': 'unverified', 'reviewer_notes': ''})
    write_rows(out / 'review.csv', records)
    print(f'{len(records)} borderline cases, {2 * len(records)} s:', (out / 'borderline_with_context.wav').resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('features', 'calibrate', 'build', 'natural', 'evaluate', 'pack',
                                            'label', 'merge', 'approve', 'expand'))
    parser.add_argument('--relaxed', action='store_true')
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--feedback')
    parser.add_argument('--archive')
    parser.add_argument('--out')
    parser.add_argument('--inputs', nargs='+')
    args = parser.parse_args()
    {'features': features, 'calibrate': calibrate, 'build': build, 'natural': natural_check,
     'evaluate': evaluate, 'pack': pack, 'label': label_archive, 'merge': merge_sets,
     'approve': approve, 'expand': expand_validation}[args.command](args)
