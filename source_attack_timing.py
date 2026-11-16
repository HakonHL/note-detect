"""Explicit source-attack annotations; never silently trust source cut boundaries."""

import csv
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np


def load_attack_times(path):
    result = {}
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['file'], int(row['pick_index'])
            if key in result:
                raise ValueError(f'Duplicate source attack: {key}')
            result[key] = row
    return result


def resolve_attack_times(root, file, original, annotations):
    resolved = []
    source_hash = hashlib.sha256((Path(root) / file).read_bytes()).hexdigest()
    for index, previous in enumerate(original):
        row = annotations.get((file, index))
        if row is None or row['status'] != 'verified':
            raise ValueError(f'Unverified source onset: {file}:{index}')
        if row['source_sha256'] != source_hash:
            raise ValueError(f'Changed source audio: {file}')
        if abs(float(row['original_time_s']) - previous) > 1e-5:
            raise ValueError(f'Original pick timing changed: {file}:{index}')
        resolved.append(float(row['onset_s']))
    if any(second <= first for first, second in zip(resolved, resolved[1:])):
        raise ValueError(f'Corrected attacks must be strictly ordered: {file}')
    return resolved


def align_sustain(audio, onset_s, rate=16000, preroll_s=.01):
    shift = round((onset_s - preroll_s) * rate)
    if shift >= len(audio):
        raise ValueError('Verified onset lies outside source audio')
    return audio[shift:] if shift >= 0 else np.pad(audio, (-shift, 0))


def approve_first_attacks(root, candidates, baseline):
    root = Path(root)
    reviewed = load_attack_times(candidates)
    annotations = load_attack_times(baseline)
    with (root / 'repick_picks.csv').open(newline='') as stream:
        original_rows = list(csv.DictReader(stream))
    first = {row['file']: row for row in original_rows if int(row['pick_index']) == 0}
    if set(reviewed) != {(file, 0) for file in first}:
        raise ValueError('Reviewed first attacks must cover every re-pick clip exactly once')
    for file, original in first.items():
        candidate = reviewed[file, 0]
        source_hash = hashlib.sha256((root / file).read_bytes()).hexdigest()
        if candidate['source_sha256'] != source_hash:
            raise ValueError(f'Changed source audio: {file}')
        if abs(float(candidate['original_time_s']) - float(original['time_in_clip_s'])) > 1e-5:
            raise ValueError(f'Candidate refers to different original timing: {file}')
        onset = float(candidate['onset_s'])
        later = [float(row['time_in_clip_s']) for row in original_rows
                 if row['file'] == file and int(row['pick_index']) > 0]
        if not np.isfinite(onset) or onset < 0 or (later and onset >= min(later)):
            raise ValueError(f'Invalid reviewed first attack: {file}')
        annotations[file, 0] = {**candidate, 'status': 'verified',
                                'basis': 'user_approved_red_line_all_first_attacks_20261027'}
    corrected = []
    previous = {}
    for original in original_rows:
        file, index = original['file'], int(original['pick_index'])
        annotation = annotations.get((file, index))
        onset = float(annotation['onset_s']) if index == 0 else float(original['time_in_clip_s'])
        updated = {**original, 'original_time_in_clip_s': original['time_in_clip_s'],
                   'time_in_clip_s': format(onset, '.6f'),
                   'gap_since_previous_s': '' if file not in previous else format(onset - previous[file], '.6f'),
                   'timing_status': 'verified' if index == 0 else (annotation or {}).get('status', 'pending'),
                   'timing_basis': annotation['basis'] if index == 0 else 'original_later_pick_time_unchanged'}
        previous[file] = onset
        corrected.append(updated)
    return list(annotations.values()), corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('recordings/realchords/pickup_long_notes'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/source_attack_review_20261027'))
    parser.add_argument('--approve-first-attacks', type=Path, help='user-approved complete first-attack candidate CSV')
    parser.add_argument('--baseline', type=Path, default=Path('artifacts/source_attack_review_20261027/source_attack_times.csv'))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Choose an empty review directory')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.approve_first_attacks:
        annotations, corrected = approve_first_attacks(args.root, args.approve_first_attacks, args.baseline)
        for name, output in [('source_attack_times.csv', annotations), ('repick_picks.corrected.csv', corrected)]:
            with (args.out / name).open('w', newline='') as stream:
                fields = list(dict.fromkeys(key for row in output for key in row))
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader(); writer.writerows(output)
        report = {'verified_first_attacks': sum(row['status'] == 'verified' and row['file'].startswith('repick/')
                                              and int(row['pick_index']) == 0 for row in annotations),
                  'total_annotation_rows': len(annotations), 'repick_events': len(corrected),
                  'verified_later_attacks': sum(row['status'] == 'verified' and row['file'].startswith('repick/')
                                               and int(row['pick_index']) > 0 for row in annotations),
                  'verified_sustained_sources': sum(row['status'] == 'verified' and row['file'].startswith('full/')
                                                   for row in annotations),
                  'candidate_file': str(args.approve_first_attacks),
                  'candidate_sha256': hashlib.sha256(args.approve_first_attacks.read_bytes()).hexdigest(),
                  'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                  'original_pick_csv_sha256': hashlib.sha256((args.root / 'repick_picks.csv').read_bytes()).hexdigest(),
                  'audio_modified': False, 'training_started': False}
        (args.out / 'approval.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    rows = []
    proposals = {('repick/A/A_f08.wav', 0): .188, ('repick/B/B_f05.wav', 0): .028}
    source_rows = list(csv.DictReader((args.root / 'repick_picks.csv').open()))
    source_rows += [{'file': row['file'], 'pick_index': 0, 'time_in_clip_s': .01}
                    for row in csv.DictReader((args.root / 'notes_full.csv').open())]
    for row in source_rows:
        key = row['file'], int(row['pick_index'])
        candidate = proposals.get(key)
        rows.append({'file': key[0], 'pick_index': key[1], 'original_time_s': float(row['time_in_clip_s']),
                     'onset_s': candidate if candidate is not None else '',
                     'status': 'candidate' if candidate is not None else 'pending',
                     'source_sha256': hashlib.sha256((args.root / key[0]).read_bytes()).hexdigest(),
                     'basis': 'spectral_attack_candidate_requires_review' if candidate is not None else 'not_yet_audited'})
    with (args.out / 'source_attack_times.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    from event_midi_prototype import groups_from_events
    case = [{'start_s': .5, 'onset_s': .518, 'midi': 64},
            {'start_s': .5, 'onset_s': .678, 'midi': 53}]
    proposal = {'crop': 'natural_repicks_03.wav', 'status': 'candidate_times_not_training_ground_truth',
                'original_group': {'time_s': .5, 'midi': [53, 64]},
                'proposed_separate_groups': [(time, sorted(notes)) for time, notes in groups_from_events(case)],
                'basis': 'Source attack candidates at 0.028s (E4) and 0.188s (F3), source placement offset 0.49s.',
                'training_started': False, 'original_audio_or_labels_modified': False}
    (args.out / 'crop03_grouping_proposal.json').write_text(json.dumps(proposal, indent=2))
    print('Wrote', len(rows), 'source attack review rows; all pending/candidate, none silently verified')
    print('Crop03 proposed groups:', proposal['proposed_separate_groups'])


if __name__ == '__main__':
    main()