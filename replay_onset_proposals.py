#!/usr/bin/env python3
"""Continuous replay of the causal DSP onset score over fully annotated recordings:
proposal recall per technique and unmatched proposals per minute, by threshold."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from event_midi_prototype import detect_onsets, event_features
from prepare_onset_training_data import audio_window
from preview_onset_training_data import tone
from train_acd_events import merge_onsets

RATE = 16000
EVENTS = Path('artifacts/onset_combined_data_v3_20261110/events.csv')
ARCHIVE = Path('recordings/onset.zip')
EARLY_S, LATE_S = .03, .05
UNREVIEWED_SOURCES = frozenset({'recordings/realchords/pickup/noise.mp3'})


def load_recordings():
    with EVENTS.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['source_id'].startswith(f'{ARCHIVE}!')]
    by_member = defaultdict(list)
    for row in rows:
        if row['accepted'] == 'True':
            by_member[row['source_id'].split('!', 1)[1]].append(row)
    with ZipFile(ARCHIVE) as archive:
        for member, events in sorted(by_member.items()):
            stereo, rate = sf.read(BytesIO(archive.read(member)), always_2d=True, dtype='float32')
            yield member, resample_poly(stereo.mean(axis=1), RATE, rate).astype(np.float32), events


def match(proposals, events):
    """Greedy one-to-one matching; a slide may match anywhere from its start to its arrival."""
    spans = sorted((float(e['onset_s']) - EARLY_S, float(e['end_s']) + LATE_S, i) for i, e in enumerate(events))
    used, hits = set(), {}
    for time in proposals:
        for start, stop, index in spans:
            if index not in used and start <= time <= stop:
                used.add(index)
                hits[index] = time - float(events[index]['onset_s'])
                break
    return hits, len(proposals) - len(used)


def replay_metrics(times, events, duration):
    hits, extra = match(times, events)
    totals = Counter(event['technique'] for event in events)
    found = Counter(events[index]['technique'] for index in hits)
    return {'proposals': len(times), 'matched': len(hits), 'missed': len(events) - len(hits),
            'extra': extra, 'extra_per_minute': extra / (duration / 60),
            'recall': len(hits) / len(events) if events else None,
            'by_technique': {technique: {'matched': found[technique], 'events': count}
                             for technique, count in sorted(totals.items())}}


def confirmation_recordings(reference_only):
    reference = Path('recordings/realchords/pickup_long/referenceTrack.wav')
    stereo, rate = sf.read(reference, always_2d=True, dtype='float32')
    audio = resample_poly(stereo.mean(axis=1), RATE, rate).astype(np.float32)
    with reference.with_suffix('.events.csv').open(newline='') as stream:
        events = [{'onset_s': float(row['time_s']), 'end_s': float(row['time_s']),
                   'technique': 'pick_or_repick'} for row in csv.DictReader(stream)
                  if row['event'] in ('on', 'repick')]
    yield str(reference), audio, events, 'reused_development_reference'
    if reference_only:
        return
    for member, audio, events in load_recordings():
        yield member, audio, events, 'onset_training_source_not_independent'
    yield 'controlled_silence', np.zeros(8 * RATE, np.float32), [], 'controlled_no_event_probe'
    rng = np.random.default_rng(20261110)
    for rms_counts in (3, 40, 100):
        audio = rng.normal(0, rms_counts / 32768, 20 * RATE).astype(np.float32)
        yield f'controlled_noise_rms_{rms_counts}', audio, [], 'synthetic_not_laptop_noise'
    noise = Path('recordings/realchords/pickup/noise.mp3')
    if str(noise) in UNREVIEWED_SOURCES:
        return
    stereo, rate = sf.read(noise, always_2d=True, dtype='float32')
    audio = resample_poly(stereo.mean(axis=1), RATE, rate).astype(np.float32)
    yield str(noise), audio, [], 'recorded_noise_assumed_no_intended_attacks'


def write_table(path, records, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def timing_review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f'Refusing to overwrite timing diagrams: {args.out}')
    pack = args.timing_review
    manifest = json.loads((pack / 'review_manifest.json').read_text())
    with (pack / 'proposals.csv').open(newline='') as stream:
        proposals = list(csv.DictReader(stream))
    by_source = defaultdict(list)
    for row in proposals:
        by_source[row['source']].append(row)
    source_info = {source['source']: source for source in manifest['sources']}
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, audio, events, provenance in confirmation_recordings(args.reference_only):
        source = source_info[name]
        if hashlib.sha256(audio.tobytes()).hexdigest() != source['audio_sha256']:
            raise ValueError(f'Source changed since listening review: {name}')
        candidates = by_source[name]
        duration = len(audio) / RATE
        span = 2. if duration <= 20 else 8.
        sections = int(np.ceil(duration / span))
        figure, axes = plt.subplots(sections * 2, 1, figsize=(18, sections * 3.2 + 1.4),
                                    gridspec_kw={'height_ratios': [2., 1.] * sections}, squeeze=False)
        figure.patch.set_facecolor('white')
        plotted = []
        for section in range(sections):
            start, end = section * span, min((section + 1) * span, duration)
            wave_axis, score_axis = axes[2 * section, 0], axes[2 * section + 1, 0]
            first, last = round(start * RATE), round(end * RATE)
            segment = audio[first:last] * 10 ** (source['review_gain_db'] / 20)
            bucket = max(1, int(np.ceil(len(segment) / 1800)))
            offsets = np.arange(0, len(segment), bucket)
            low = np.minimum.reduceat(segment, offsets)
            high = np.maximum.reduceat(segment, offsets)
            wave_axis.fill_between(start + offsets / RATE, low, high, color='#37474f', linewidth=.4)
            wave_axis.set_ylim(-1.05, 1.55)
            wave_axis.set_yticks([-.8, 0, .8])
            wave_axis.set_ylabel('Waveform', fontsize=9)
            score_axis.set_ylim(-.05, 1.05)
            score_axis.set_yticks([0, .5, 1])
            score_axis.set_ylabel('P(event)', fontsize=9)
            score_axis.axhline(.9, color='#555555', linestyle='--', linewidth=.8)
            selected = [row for row in candidates if start <= float(row['onset_s']) < end]
            for row in selected:
                time = float(row['onset_s'])
                probability = float(row['seed42_probability']) if row['seed42_probability'] else None
                color = '#b33a20' if probability is not None and probability >= .9 else '#b77b13'
                wave_axis.axvline(time, color=color, linewidth=.7, alpha=.8)
                wave_axis.text(time, 1.02, row['proposal_id'], rotation=90, ha='center', va='bottom',
                               fontsize=6, color=color)
                plotted.append(row['proposal_id'])
            for seed, color, marker in ((42, '#b33a20', 'o'), (43, '#176a9b', 'x'), (44, '#6d4c82', '+')):
                scored = [row for row in selected if row[f'seed{seed}_probability']]
                score_axis.scatter([float(row['onset_s']) for row in scored],
                                   [float(row[f'seed{seed}_probability']) for row in scored],
                                   s=16, marker=marker, color=color, alpha=.8, label=f'Seed {seed}')
            for index, event in enumerate(events):
                time = float(event['onset_s'])
                if start <= time < end:
                    wave_axis.axvline(time, color='#16834a', linewidth=1.3, linestyle='--')
                    wave_axis.text(time, -.98, f'R{index}: {event["technique"]}', rotation=90,
                                   fontsize=6, color='#16834a', ha='right', va='bottom',
                                   bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .7, 'pad': 1})
                arrival = float(event['end_s'])
                if arrival > time and time < end and arrival >= start:
                    wave_axis.axvspan(max(time, start), min(arrival, end), color='#16834a', alpha=.12)
            if provenance == 'reused_development_reference':
                with Path(name).with_suffix('.events.csv').open(newline='') as stream:
                    for event in csv.DictReader(stream):
                        time = float(event['time_s'])
                        if event['event'] == 'off' and start <= time < end:
                            wave_axis.axvline(time, color='#176a9b', linestyle=':', linewidth=1.)
            for axis in (wave_axis, score_axis):
                axis.set_xlim(start, end)
                axis.xaxis.set_major_locator(MultipleLocator(.25 if span == 2 else 1))
                axis.grid(axis='x', color='#dddddd', linewidth=.5)
                axis.tick_params(labelsize=8)
                axis.spines[['top', 'right']].set_visible(False)
            wave_axis.tick_params(labelbottom=False)
            score_axis.set_xlabel('Original recording time (s)', fontsize=9)
            wave_axis.set_title(f'{start:.3f}-{end:.3f} s', loc='left', fontsize=9, pad=2)
        legend = [Line2D([0], [0], color='#16834a', linestyle='--', label='Approved event timing (R index)'),
                  Line2D([0], [0], color='#b33a20', label='DSP proposal: seed 42 accepts'),
                  Line2D([0], [0], color='#b77b13', label='DSP proposal: seed 42 rejects / unavailable'),
                  Line2D([0], [0], color='#176a9b', linestyle=':', label='Reviewed release (reference only)'),
                  Line2D([0], [0], color='#b33a20', marker='o', linestyle='', label='Seed 42 score'),
                  Line2D([0], [0], color='#176a9b', marker='x', linestyle='', label='Seed 43 score'),
                  Line2D([0], [0], color='#6d4c82', marker='+', linestyle='', label='Seed 44 score'),
                  Line2D([0], [0], color='#555555', linestyle='--', label='Confirmation threshold: 0.90')]
        figure.suptitle(f'{Path(name).stem} | DSP threshold {manifest["dsp_threshold"]:g} | '
                        f'{len(candidates)} proposals | {len(events)} approved events', fontsize=14, y=.995)
        figure.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .982), ncol=4, fontsize=9)
        figure.text(.5, .012, 'Proposal IDs match proposals.csv. Colors indicate model decisions, NOT approved labels. '
                    'Scores are drawn at event time; confirmation requires +96 ms audio. '
                    f'Waveform listening gain: {source["review_gain_db"]:+.1f} dB.', ha='center', fontsize=8)
        figure.subplots_adjust(top=1 - .9 / (sections * 3.2 + 1.4), bottom=.075,
                               left=.055, right=.985, hspace=.65)
        filename = Path(source['review_wav']).stem + '_timing.png'
        figure.savefig(args.out / filename, dpi=120)
        plt.close(figure)
        if plotted != [row['proposal_id'] for row in candidates]:
            raise ValueError(f'Diagram lost or reordered proposals: {name}')
        outputs.append({'source': name, 'image': filename, 'proposals': len(plotted),
                        'approved_events': len(events), 'duration_s': duration, 'section_s': span})
        print(f'{filename}: {sections} sections, {len(plotted)} proposals', flush=True)
    (args.out / 'index.json').write_text(json.dumps({'listening_pack': str(pack), 'diagrams': outputs}, indent=2))
    print('Saved timing diagrams:', args.out.resolve(), flush=True)


def beep_review(args):
    if len(args.thresholds) != 1:
        raise ValueError('Choose exactly one DSP threshold for the listening review')
    destination = args.beep_review
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f'Refusing to overwrite review pack: {destination}')
    threshold = args.thresholds[0]
    replay_path = Path('artifacts/onset_confirmer_replay_20261110.json')
    previous = json.loads(replay_path.read_text())
    saved_hashes = {(row['source'], row['dsp_threshold']): row['audio_sha256']
                    for row in previous['results']}
    with replay_path.with_suffix('.csv').open(newline='') as stream:
        scores = {(row['source'], float(row['dsp_threshold']), round(float(row['onset_s']) * RATE),
                   int(row['seed'])): row['probability'] for row in csv.DictReader(stream)}
    destination.mkdir(parents=True, exist_ok=True)
    proposals_table, sources_table, missed_table, windows = [], [], [], []
    beep = tone(RATE, 1200, duration=.012)
    for source_index, (name, audio, events, provenance) in enumerate(
            confirmation_recordings(args.reference_only)):
        digest = hashlib.sha256(audio.tobytes()).hexdigest()
        if saved_hashes.get((name, threshold)) != digest:
            raise ValueError(f'Source differs from the scored replay: {name}')
        duration = len(audio) / RATE
        proposals = detect_onsets(audio, threshold)
        filename = f'{source_index:02d}_{Path(name).stem}_dsp_proposals.wav'
        gain = min(.8 / float(np.max(np.abs(audio))), 100.) if np.any(audio) else 1.
        marker = np.zeros(len(audio), np.float32)
        release_times = []
        if provenance == 'reused_development_reference':
            with Path(name).with_suffix('.events.csv').open(newline='') as stream:
                release_times = [float(row['time_s']) for row in csv.DictReader(stream)
                                 if row['event'] == 'off']
        for proposal_index, (time, available) in enumerate(proposals):
            first = round(time * RATE)
            count = min(len(beep), len(marker) - first)
            marker[first:first + count] += beep[:count]
            nearby = [index for index, event in enumerate(events)
                      if float(event['onset_s']) - EARLY_S <= time <= float(event['end_s']) + LATE_S]
            ambiguous = any(float(event['onset_s']) - .15 <= time <= float(event['end_s']) + .15
                            for event in events)
            nearest = min(events, key=lambda event: abs(time - float(event['onset_s']))) if events else None
            window = audio_window(audio, time)
            rms_db = float(20 * np.log10(max(float(np.sqrt(np.mean(window**2))), 1e-12)))
            if nearby:
                category = 'near_reviewed_attack_not_automatically_positive'
            elif ambiguous:
                category = 'near_event_ambiguous'
            elif any(abs(time - release) <= .08 for release in release_times):
                category = 'near_reviewed_release_unverified'
            elif not events:
                category = 'noise_candidate_unverified'
            elif rms_db < -55:
                category = 'quiet_candidate_unverified'
            else:
                category = 'sustain_or_other_unverified'
            row = {'example_id': len(windows), 'proposal_id': f'{source_index:02d}_{proposal_index:04d}',
                   'source': name, 'audio_sha256': digest, 'source_group': name,
                   'provenance': provenance, 'dsp_threshold': threshold, 'onset_s': time,
                   'proposal_available_s': available, 'window_start_s': time - .1,
                   'window_end_s': time + .096, 'complete_post_context': time + .096 <= duration,
                   'rms_dbfs': rms_db, 'category_hint': category,
                   'nearby_reviewed_event_indices': ' '.join(map(str, nearby)),
                   'nearest_reviewed_onset_s': nearest['onset_s'] if nearest else '',
                   'nearest_reviewed_technique': nearest['technique'] if nearest else '',
                   'nearest_reviewed_offset_ms': (time - float(nearest['onset_s'])) * 1000 if nearest else '',
                   'seed42_probability': scores.get((name, threshold, first, 42), ''),
                   'seed43_probability': scores.get((name, threshold, first, 43), ''),
                   'seed44_probability': scores.get((name, threshold, first, 44), ''),
                   'review_wav': filename, 'review_gain_db': float(20 * np.log10(gain)),
                   'review_label': '', 'review_status': 'unverified', 'review_notes': '',
                   'eligible_for_training': False,
                   'exclude_from_training': provenance == 'reused_development_reference'}
            proposals_table.append(row)
            windows.append(window)
        sf.write(destination / filename, np.column_stack((audio * gain, marker)), RATE, subtype='PCM_24')
        hits, _ = match([time for time, _ in proposals], events)
        for index, event in enumerate(events):
            if index not in hits:
                missed_table.append({'source': name, 'event_index': index, 'onset_s': event['onset_s'],
                                     'end_s': event['end_s'], 'technique': event['technique'],
                                     'status': 'reviewed_event_without_matching_proposal'})
        sources_table.append({'source': name, 'audio_sha256': digest, 'provenance': provenance,
                              'duration_s': duration, 'proposal_count': len(proposals),
                              'reviewed_events': len(events), 'unmatched_reviewed_events': len(events) - len(hits),
                              'review_wav': filename, 'review_gain_db': float(20 * np.log10(gain))})
        print(f'{filename}: {duration:.2f}s, {len(proposals)} beeps, '
              f'{len(events) - len(hits)} reviewed events without proposals', flush=True)
    write_table(destination / 'proposals.csv', proposals_table, list(proposals_table[0]))
    write_table(destination / 'sources.csv', sources_table, list(sources_table[0]))
    write_table(destination / 'unmatched_reviewed_events.csv', missed_table,
                ['source', 'event_index', 'onset_s', 'end_s', 'technique', 'status'])
    np.savez_compressed(destination / 'windows.npz', audio=np.stack(windows), sample_rate=RATE,
                        example_id=np.arange(len(windows)))
    manifest = {'dsp_threshold': threshold, 'proposals': len(proposals_table), 'sources': sources_table,
                'sample_rate_hz': RATE, 'beep': {'channel': 'right', 'frequency_hz': 1200, 'duration_ms': 12,
                                               'lead_ms': 0, 'meaning': 'actual DSP proposal, not an accepted event'},
                'left_channel': 'Mono model audio, constant listening gain only; full duration retained.',
                'raw_windows': 'Unamplified float32 mono, 100 ms pre / 96 ms post; order matches example_id. '
                               'Out-of-range samples zero-padded; incomplete tails flagged, not trainable.',
                'review': 'Every proposal is unverified with an empty label. Category hints and nearby reviewed '
                          'events are context, never automatic negative or positive labels. Multiple beeps '
                          'around one attack may be duplicates. No beeps are invented for missed reviewed events.',
                'training': 'Not started. No rows eligible before review. Source-group split remains unresolved. '
                            'Development reference excluded from training; existing approvals untouched.',
                'limitations': 'Host-original audio, not laptop analog capture. Python RMS-gated proposals differ '
                               'from the current firmware spectral-peak gate. Synthetic noise is not laptop noise.',
                'replay_report': str(replay_path), 'replay_sha256': hashlib.sha256(replay_path.read_bytes()).hexdigest()}
    (destination / 'review_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Saved listening review:', destination.resolve(), flush=True)


def confirm_replay(args):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if args.out.exists() or args.out.with_suffix('.csv').exists():
        raise ValueError(f'Refusing to overwrite replay outputs: {args.out}')
    training = json.loads((args.confirm_run / 'scores.json').read_text())
    candidates = []
    results = []
    for name, audio, events, provenance in confirmation_recordings(args.reference_only):
        duration = len(audio) / RATE
        for threshold in args.thresholds:
            proposals = detect_onsets(audio, threshold)
            usable = [index for index, (time, _) in enumerate(proposals) if time + .096 <= duration]
            features = np.stack([event_features(audio, proposals[index][0], 96) for index in usable]) \
                if usable else np.empty((0, 25, 97, 3), np.float32)
            if features.shape[1:] != (25, 97, 3):
                raise ValueError(f'Feature contract mismatch: {features.shape}')
            entry = {'source': name, 'provenance': provenance, 'duration_s': duration,
                     'audio_sha256': hashlib.sha256(audio.tobytes()).hexdigest(),
                     'dsp_threshold': threshold, 'unavailable_tail_candidates': len(proposals) - len(usable),
                     'baseline': replay_metrics([time for time, _ in proposals], events, duration),
                     'seeds': {}}
            for seed in args.seeds:
                tf.keras.backend.clear_session()
                model_path = args.confirm_run / f'float_seed{seed}.keras'
                model = tf.keras.models.load_model(model_path, compile=False)
                if model.input_shape != (None, 25, 97, 3) or model.output_shape != (None, 1):
                    raise ValueError(f'Unexpected model contract: {model_path}')
                selected = training['scores'][str(seed)]['selected_validation']['threshold']
                probability = np.full(len(proposals), np.nan)
                if usable:
                    logits = model.predict(features, batch_size=64, verbose=0).reshape(-1)
                    probability[usable] = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
                accepted = [time for (time, _), score in zip(proposals, probability) if score >= selected]
                entry['seeds'][str(seed)] = {
                    'threshold': selected, 'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    **replay_metrics(accepted, events, duration)}
                for (time, available), score in zip(proposals, probability):
                    candidates.append({'source': name, 'provenance': provenance, 'dsp_threshold': threshold,
                                       'seed': seed, 'onset_s': time, 'proposal_available_s': available,
                                       'confirm_audio_ready_s': max(available, time + .096),
                                       'probability': float(score) if np.isfinite(score) else '',
                                       'accepted': bool(score >= selected), 'threshold': selected})
                measured = entry['seeds'][str(seed)]
                print(f'{name} DSP={threshold:g} seed={seed} '
                      f'matched={measured["matched"]}/{len(events)} extra={measured["extra"]} '
                      f'vs DSP {entry["baseline"]["matched"]}/{len(events)} '
                      f'extra={entry["baseline"]["extra"]}', flush=True)
                del model
            results.append(entry)
    report = {'model_run': str(args.confirm_run), 'results': results,
              'policy': 'Saved validation thresholds only; no tuning, training, or 80 ms merging. '
                        'One-to-one timing matching: -30/+50 ms, slides through target arrival.',
              'limitations': 'Host float inference on original audio, not captured PCM1808 audio. '
                             'Technique recordings were used to train the onset model. '
                             'Reference is a reused development recording. Synthetic noise does not '
                             'reproduce the laptop input. No MCU timing or int8/Axon validation. '
                             'Candidate availability excludes compute time. Existing Python DSP uses an '
                             'RMS gate whereas current firmware uses a spectral-peak gate.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    with args.out.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'provenance', 'dsp_threshold', 'seed',
            'onset_s', 'proposal_available_s', 'confirm_audio_ready_s', 'probability', 'accepted', 'threshold'])
        writer.writeheader()
        writer.writerows(candidates)
    print('Saved', args.out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[2, 3, 4, 5, 6, 8, 10])
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_replay_dsp_20261110.json'))
    parser.add_argument('--confirm-run', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--beep-review', type=Path, help='Render actual DSP proposals for listening and label review')
    parser.add_argument('--timing-review', type=Path, help='Render waveform diagrams for an existing beep-review pack')
    args = parser.parse_args()
    if args.timing_review:
        timing_review(args)
        return
    if args.beep_review:
        beep_review(args)
        return
    if args.confirm_run:
        confirm_replay(args)
        return
    recordings = list(load_recordings())
    minutes = sum(len(audio) for _, audio, _ in recordings) / RATE / 60
    report = {'recordings': {member: {'events': len(events), 'seconds': round(len(audio) / RATE, 2),
                                      'techniques': dict(Counter(e['technique'] for e in events))}
                             for member, audio, events in recordings},
              'match_window': f'-{EARLY_S * 1000:.0f} ms to +{LATE_S * 1000:.0f} ms (slides: through arrival)',
              'results': {}}
    for threshold in args.thresholds:
        for merged in (False, True):
            totals, found, offsets, extra = Counter(), Counter(), [], 0
            for _, audio, events in recordings:
                proposals = [onset for onset, _ in detect_onsets(audio, threshold)]
                if merged:
                    proposals = merge_onsets(proposals)
                hits, unmatched = match(proposals, events)
                extra += unmatched
                for index, event in enumerate(events):
                    totals[event['technique']] += 1
                    if index in hits:
                        found[event['technique']] += 1
                        offsets.append(hits[index])
            key = f'{threshold:g}{"_merged80ms" if merged else ""}'
            result = {'recall': {t: f'{found[t]}/{totals[t]}' for t in sorted(totals)},
                      'overall_recall': sum(found.values()) / sum(totals.values()),
                      'unmatched_per_minute': extra / minutes,
                      'offset_ms_median': float(np.median(offsets) * 1000) if offsets else None,
                      'offset_ms_p90_abs': float(np.percentile(np.abs(offsets), 90) * 1000) if offsets else None}
            report['results'][key] = result
            print(f'{key:16s} recall {result["overall_recall"]:.3f} unmatched/min {result["unmatched_per_minute"]:6.1f} '
                  f'| {" ".join(f"{t}={v}" for t, v in result["recall"].items())}', flush=True)
    args.out.write_text(json.dumps(report, indent=2))
    print('Saved', args.out.resolve())


if __name__ == '__main__':
    main()
