#!/usr/bin/env python3
"""Prepare source-grouped onset windows from reviewed historical and new attacks."""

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

from preview_onset_training_data import tone


ROOT = Path('recordings/realchords/pickup_long_notes')
TIMINGS = Path('artifacts/verified_all_reviewed_timings_20261027/source_attack_times.csv')
NEW_REVIEW = Path('artifacts/onset_beep_review_v2_20261110')
RATE, PRE_S, POST_S, GUARD_S = 16000, .1, .096, .15


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def write_rows(path, records):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def safe_negative(center, duration, events):
    start, stop = center - PRE_S, center + POST_S
    return start >= 0 and stop <= duration and all(
        stop < float(event['onset_s']) - GUARD_S or start > float(event['end_s']) + GUARD_S
        for event in events)


def audio_window(audio, center):
    first = round(center * RATE) - round(PRE_S * RATE)
    count = round((PRE_S + POST_S) * RATE)
    result = np.zeros(count, dtype=np.float32)
    left, right = max(0, first), min(len(audio), first + count)
    if right > left:
        result[left - first:right - first] = audio[left:right]
    return result


def prepare(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Refusing to overwrite {out}')
    sources, events = {}, []
    excluded = {row['pick_id'] for row in rows(ROOT / 'review_exclusions.csv')}
    position_report = json.loads(Path('artifacts/all_events_common_harmony_milder_asymmetric_20261109/scores.json').read_text())
    positions = {tuple(position) for position in position_report['held_out_positions']}
    reference_files = {row['source_file'] for row in rows('captures/five_note_reference_20261028/reference.csv')}
    inventory = {row['file']: row for path in ('notes_full.csv', 'repick_clips.csv') for row in rows(ROOT / path)}
    reserved_groups = set()
    for row in rows(TIMINGS):
        if row['status'] != 'verified':
            raise ValueError(f'Unreviewed historical event: {row}')
        member = row['file']
        metadata = inventory[member]
        path = ROOT / member
        source_id = str(path)
        group = f'old:{metadata["source"]}'
        if (int(metadata['string']), int(metadata['fret'])) in positions or member in reference_files:
            reserved_groups.add(group)
        source = sources.setdefault(source_id, {'file': source_id, 'archive': '', 'sha256': row['source_sha256'],
                                                'group': group, 'origin': 'historical_reviewed', 'unsafe_negatives': False})
        if source['sha256'] != row['source_sha256']:
            raise ValueError(f'Conflicting hashes: {source_id}')
        event_id = f'{source_id}#{row["pick_index"]}'
        rejected = event_id in excluded
        source['unsafe_negatives'] |= rejected
        onset = float(row['onset_s'])
        events.append({'source_id': source_id, 'event_id': event_id, 'onset_s': onset, 'end_s': onset,
                       'technique': 'repick' if member.startswith('repick/') and int(row['pick_index']) else 'pick',
                       'accepted': not rejected, 'basis': row['basis']})

    for directory in (Path('recordings/acd_notes_v2_20261029'), Path('recordings/acd_v2_notes_20261030')):
        for row in rows(directory / 'notes.csv'):
            if row['status'] != 'accepted':
                continue
            path = directory / row['file']
            source_id = str(path)
            group = f'acd:{row["source_member"]}'
            if directory.name == 'acd_notes_v2_20261029':
                reserved_groups.add(group)
            sources[source_id] = {'file': source_id, 'archive': '', 'sha256': '', 'group': group,
                                  'origin': directory.name, 'unsafe_negatives': False}
            onset = float(row['onset_in_clip_s'])
            events.append({'source_id': source_id, 'event_id': f'{source_id}#{row["note_id"]}',
                           'onset_s': onset, 'end_s': onset, 'technique': 'pick', 'accepted': True,
                           'basis': f'accepted notes.csv; {row.get("review_reasons", "")} '})

    new_archive = Path('recordings/onset.zip')
    archive_hash = digest(new_archive.read_bytes())
    review_manifest = json.loads((NEW_REVIEW / 'review_manifest.json').read_text())
    if archive_hash != review_manifest['archive_sha256']:
        raise ValueError('New recording archive changed since reviewed previews')
    group_indices = Counter()
    for row in rows(NEW_REVIEW / 'annotations.csv'):
        member = row['source_file']
        source_id = f'{new_archive}!{member}'
        sources.setdefault(source_id, {'file': member, 'archive': str(new_archive), 'sha256': row['source_sha256'],
                                       'group': f'new:{member}', 'origin': 'onset_review_v2', 'unsafe_negatives': False})
        index = group_indices[row['group_id']]
        group_indices[row['group_id']] += 1
        technique = row['attack_type']
        if 'UpDown' in member:
            technique = 'strum_down' if index % 2 == 0 else 'strum_up'
        elif 'APullOff' in member:
            technique = 'pick' if index % 2 == 0 else 'pull_off'
        elif 'GPullOff' in member:
            technique = 'pick' if index == 0 else ('pull_off' if index % 2 else 'hammer_on')
        onset = float(row['start_s'])
        events.append({'source_id': source_id, 'event_id': row['event_id'], 'onset_s': onset,
                       'end_s': float(row['target_s']) if row['target_s'] else onset,
                       'technique': technique, 'accepted': True,
                       'basis': 'User approved v2 beep-preview timings 2026-11-10; technique inferred from described sequence.'})

    eligible_groups = sorted({source['group'] for source in sources.values()} - reserved_groups)
    ordered = sorted((group for group in eligible_groups if not group.startswith('new:')),
                     key=lambda group: digest(group.encode()))
    validation_count = min(max(2, round(len(ordered) * .2)), max(0, len(ordered) - 1))
    validation_groups = set(ordered[:validation_count])
    for source in sources.values():
        group = source['group']
        source['split'] = 'reserved_test' if group in reserved_groups else ('validation' if group in validation_groups else 'train')
    by_source = defaultdict(list)
    for event in events:
        by_source[event['source_id']].append(event)

    examples, windows, previews, source_records = [], [], [], []
    with ZipFile(new_archive) as archive:
        for source_id, source in sources.items():
            payload = archive.read(source['file']) if source['archive'] else Path(source['file']).read_bytes()
            source_hash = digest(payload)
            if source['sha256'] and source['sha256'] != source_hash:
                raise ValueError(f'Source hash changed: {source_id}')
            source['sha256'] = source_hash
            stereo, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
            audio = resample_poly(stereo.mean(axis=1), RATE, rate).astype(np.float32)
            duration = len(audio) / RATE
            source_records.append({'source_id': source_id, **source, 'duration_s': duration})
            candidates = []
            source_events = by_source[source_id]
            for event in source_events:
                if not 0 <= event['onset_s'] < duration:
                    raise ValueError(f'Onset outside audio: {event}')
                if not event['accepted']:
                    continue
                if event['onset_s'] + POST_S <= duration:
                    candidates.append((event['onset_s'], 1, event['technique'], event['event_id']))
                if source['unsafe_negatives']:
                    continue
                for offset in (.45, .85):
                    center = event['end_s'] + offset
                    if not safe_negative(center, duration, source_events):
                        continue
                    segment = audio_window(audio, center)
                    rms = float(np.sqrt(np.mean(segment**2)))
                    if rms >= 10 ** (-55 / 20):
                        candidates.append((center, 0, 'guarded_sustain', event['event_id']))
                        break
            seen = set()
            for center, label, category, event_id in candidates:
                key = round(center * RATE), label
                if key in seen:
                    continue
                seen.add(key)
                window = audio_window(audio, center)
                examples.append({'example_id': len(examples), 'source_id': source_id, 'source_sha256': source_hash,
                                 'group': source['group'], 'split': source['split'], 'center_s': center,
                                 'label': label, 'category': category, 'event_id': event_id,
                                 'status': 'reviewed_positive' if label else 'guarded_negative_requires_audit'})
                windows.append(window)
                if source['origin'] != 'onset_review_v2' and source['split'] == 'train':
                    rms = float(np.sqrt(np.mean(window**2)))
                    previews.append((rms, len(examples) - 1, audio_window_preview(audio, center)))

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([row['label'] for row in examples], dtype=np.int8),
                        split=np.array([row['split'] for row in examples]), sample_rate=RATE)
    write_rows(out / 'examples.csv', examples)
    write_rows(out / 'events.csv', [{**event, 'source_sha256': sources[event['source_id']]['sha256'],
                                    'split': sources[event['source_id']]['split']} for event in events])
    write_rows(out / 'sources.csv', source_records)
    preview_rows = render_previews(out, examples, previews)
    write_rows(out / 'previews.csv', preview_rows)
    report = {'sources': len(sources), 'annotated_events': len(events),
              'positive_exclusions': sum(not event['accepted'] for event in events),
              'examples_by_split_label': dict(Counter(f'{row["split"]}/{row["label"]}' for row in examples)),
              'positive_techniques': dict(Counter(event['technique'] for event in events if event['accepted'])),
              'positive_origins_by_split': dict(Counter(
                  f'{sources[row["source_id"]]["origin"]}/{row["split"]}' for row in examples if row['label'])),
              'validation_groups': sorted(validation_groups), 'reserved_groups': sorted(reserved_groups),
              'window': {'sample_rate': RATE, 'pre_s': PRE_S, 'post_s': POST_S, 'negative_guard_s': GUARD_S},
              'training_started': False, 'archive_sha256': archive_hash,
              'policy': 'Group by original source recording. Promote every sibling to reserved_test if any sibling was previously reserved. '
                        'All legacy ACD original recordings reserved because their last 30 percent were prior tests. '
                        'No negatives from contaminated source files. Negatives require a later audit. '
                        'Reserved reference tracks themselves are not loaded. No synthetic chords or slides added.',
              'limitations': 'New technique recordings are training-only: one recording per technique cannot provide independent '
                            'train and validation coverage of every technique. Historical recordings alone form validation. '
                            'Historical negative regions may contain unannotated artifacts. Whole-recording grouping is conservative. '
                            'Binary center-event windows are preparation for a pilot, not a finalized streaming detector contract.'}
    (out / 'manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('Saved', out.resolve())


def prepare_singlepick(review, archive_path, out, member='onset2/singlepick.wav', feedback_path=None):
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    manifest_path = review / 'review_manifest.json'
    annotations_path = review / 'annotations.csv'
    review_manifest = json.loads(manifest_path.read_text())
    archive_hash = digest(archive_path.read_bytes())
    if archive_hash != review_manifest['archive_sha256']:
        raise ValueError('Archive changed since the approved review')
    with ZipFile(archive_path) as archive:
        payload = archive.read(member)
    source_hash = digest(payload)
    if source_hash != review_manifest['sources'][member]['sha256']:
        raise ValueError('Source changed since the approved review')
    approved = [row for row in rows(annotations_path) if row['source_file'] == member]
    if not approved or any(row['source_sha256'] != source_hash for row in approved):
        raise ValueError('Missing annotations or inconsistent source hashes')
    excluded = []
    if feedback_path is not None:
        feedback = json.loads(feedback_path.read_text())
        if feedback['source_file'] != member:
            raise ValueError('Feedback belongs to another source')
        for event in feedback['events']:
            if event['status'] != 'excluded_from_positive_labels':
                continue
            matches = [row for row in approved if abs(float(row['start_s']) - event['source_time_s']) <= 1e-6]
            if len(matches) != 1:
                raise ValueError(f'Exclusion does not map uniquely to this review: {event}')
            excluded.append({**matches[0], 'status': 'excluded', 'reviewer_notes': event['user_feedback']})
            approved.remove(matches[0])
    stereo, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
    duration = len(stereo) / rate
    audio = resample_poly(stereo.mean(axis=1), RATE, rate).astype(np.float32)
    centers = [float(row['start_s']) for row in approved]
    if (len({row['event_id'] for row in approved}) != len(approved)
            or any(not np.isfinite(center) or not PRE_S <= center <= duration - POST_S
                   for center in centers)
            or any(later <= earlier for earlier, later in zip(centers, centers[1:]))):
        raise ValueError('Invalid event IDs, order, or crop bounds')
    source_id = f'{archive_path}!{member}'
    group = f'onset2:{member}'
    basis = ('User approved full singlepick beep review 2026-11-12; '
             'one very weak missed repick may be ignored for now. '
             'Close detections retained; incidental fretting may precede picking. '
             'Technique and pitch not individually annotated.')
    is_singlepick = member == 'onset2/singlepick.wav'
    if not is_singlepick:
        basis = ('User approved full v12 updownstrums beep review 2026-11-12; '
                 'previously confirmed slide-noise/string-release event excluded. '
                 'Reviewed timings retained, including the accepted lower-priority early timing. '
                 'Pitch and strum direction not individually annotated.')
    examples, events, windows = [], [], []
    for index, (annotation, center) in enumerate(zip(approved, centers)):
        filename = f'clips/{annotation["event_id"]}.wav'
        if Path(filename).parent != Path('clips'):
            raise ValueError('Event ID must not contain path components')
        windows.append(audio_window(audio, center))
        examples.append({'example_id': index, 'source_id': source_id, 'source_sha256': source_hash,
                         'group': group, 'split': 'train', 'center_s': center, 'label': 1,
                         'category': 'onset', 'event_id': annotation['event_id'],
                         'status': 'reviewed_positive', 'clip_wav': filename})
        events.append({'source_id': source_id, 'event_id': annotation['event_id'],
                       'onset_s': center, 'end_s': center, 'technique': 'unspecified',
                       'accepted': True, 'basis': basis, 'source_sha256': source_hash, 'split': 'train'})
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    for example, window in zip(examples, windows):
        sf.write(out / example['clip_wav'], window, RATE, subtype='FLOAT')
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.ones(len(windows), dtype=np.int8),
                        split=np.full(len(windows), 'train'), sample_rate=RATE)
    write_rows(out / 'examples.csv', examples)
    write_rows(out / 'events.csv', events)
    write_rows(out / 'annotations.csv', [
        {**row, 'event_type': 'onset', 'status': 'approved', 'reviewer_notes': basis}
        for row in approved])
    if excluded:
        write_rows(out / 'excluded.csv', excluded)
    write_rows(out / 'sources.csv', [{'source_id': source_id, 'file': member,
        'archive': str(archive_path), 'sha256': source_hash, 'group': group,
        'origin': 'onset2_user_approved_20261112', 'unsafe_negatives': True,
        'split': 'train', 'duration_s': duration}])
    report = {
        'sources': 1, 'annotated_events': len(events), 'examples_by_split_label': {'train/1': len(events)},
        'window': {'sample_rate': RATE, 'pre_s': PRE_S, 'post_s': POST_S},
        'archive': str(archive_path.resolve()), 'archive_sha256': archive_hash,
        'source_sha256': source_hash, 'review_directory': str(review.resolve()),
        'review_manifest_sha256': digest(manifest_path.read_bytes()),
        'review_annotations_sha256': digest(annotations_path.read_bytes()),
        'approval_date': '2026-11-12', 'approval_basis': basis,
        'known_missing_events': {'count': 1, 'description': 'Very weak repick', 'time_s': None,
                     'disposition': 'User permits omission for now'} if is_singlepick else [],
        'excluded_events': len(excluded),
        'feedback_file': str(feedback_path.resolve()) if feedback_path else None,
        'feedback_sha256': digest(feedback_path.read_bytes()) if feedback_path else None,
        'negative_sampling_allowed': False, 'training_started': False,
        'policy': 'Positive-only supplement to the onset dataset, not a standalone training set. '
                  'Entire source belongs to train; overlapping crops must not cross splits. '
                  'Audio is mono mean resampled to 16 kHz, without listening gain or beeps. '
                  'No event merging, timing adjustments, pitch labels, or inferred techniques.',
        'limitations': 'Approval is by full-track listening, not sample-accurate timestamp review. '
                  'Unlabeled audio is not confirmed negative. '
                      'This source was used to develop the annotation heuristics, not an independent test.',
        'other_source_feedback': {
            'onset2/natural.wav': {
                'status': 'unverified', 'user_report': 'Contains frequent muted picking during natural playing.',
                'review_implication': 'Muted picks are attacks, unlike damping or release alone. '
                                     'Rapid decay alone does not establish a false onset. '
                                     'Review removed short-decay suggestions before approving this source.'}}
    }
    (out / 'manifest.json').write_text(json.dumps(report, indent=2))
    print(f'Saved {len(events)} approved positive onset crops: {out.resolve()}')


def audio_window_preview(audio, center):
    first = round((center - .3) * RATE)
    result = np.zeros(RATE, dtype=np.float32)
    left, right = max(0, first), min(len(audio), first + RATE)
    if right > left:
        result[left - first:right - first] = audio[left:right]
    return result


def render_previews(out, examples, candidates):
    selected = []
    for category in ('pick', 'repick', 'guarded_sustain'):
        matching = sorted((item for item in candidates if examples[item[1]]['category'] == category), key=lambda item: item[0])
        if matching:
            selected.extend(matching[index] for index in sorted({0, len(matching) // 2, len(matching) - 1}))
    (out / 'previews').mkdir()
    records = []
    for number, (rms, index, audio) in enumerate(selected):
        example = examples[index]
        stereo = np.zeros((RATE, 2), dtype=np.float32)
        stereo[:, 0] = audio * min(100., .8 / max(float(np.max(np.abs(audio))), 1e-9))
        beep = tone(RATE, 1200 if example['label'] else 700)
        first = round(.3 * RATE)
        stereo[first:first + len(beep), 1] = beep
        filename = f'previews/{number:02d}_{example["category"]}_{"positive" if example["label"] else "negative"}.wav'
        sf.write(out / filename, stereo, RATE, subtype='PCM_24')
        records.append({**example, 'preview_wav': filename, 'unnormalized_window_rms': rms})
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--approved-singlepick-review', type=Path,
                        help='Explicitly export the user-approved 2026-11-12 singlepick review as positive crops')
    parser.add_argument('--approved-updownstrums-review', type=Path,
                        help='Export the approved v12 updownstrums with its confirmed slide-noise exclusion')
    parser.add_argument('--archive', type=Path, default=Path('recordings/onset2.zip'))
    args = parser.parse_args()
    if args.approved_singlepick_review is not None and args.approved_updownstrums_review is not None:
        parser.error('Choose one approved recording to export')
    if args.approved_singlepick_review is not None:
        prepare_singlepick(args.approved_singlepick_review, args.archive,
                          args.out or Path('artifacts/onset2_singlepick_approved_20261112'))
    elif args.approved_updownstrums_review is not None:
        prepare_singlepick(args.approved_updownstrums_review, args.archive,
                          args.out or Path('artifacts/onset2_updownstrums_approved_20261112'),
                          member='onset2/updownstrums.wav',
                          feedback_path=Path('artifacts/onset2_updownstrums_feedback_20261112.json'))
    else:
        prepare(args.out or Path('artifacts/onset_combined_data_20261110'))