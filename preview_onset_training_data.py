#!/usr/bin/env python3
"""Create a small, listenable preview of provisional onset positives and negatives."""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf


PREVIEW_PRE_S, PREVIEW_POST_S = .3, .7
POSITIVE_GROUPS = {
    'pick_strum': [('AUpDownAscend_000', 0), ('AUpDownAscend_006', 7),
                   ('ELowUpDownAscend_003', 4), ('ELowUpDownAscend_009', 11)],
    'pull_off': [('APullOffAscend_000', index) for index in (1, 7, 13, 19)],
    'slide': [('Slide5-7_000', index) for index in (1, 5, 9, 11)],
}
FIELDS = ('example_id', 'label', 'category', 'source_file', 'source_sha256', 'source_time_s',
          'model_window_start_s', 'model_window_end_s', 'preview_wav', 'status', 'notes')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def tone(rate, frequency, duration=.025):
    time = np.arange(round(rate * duration), dtype=np.float32) / rate
    return .65 * np.sin(2 * np.pi * frequency * time) * np.sin(np.pi * time / duration)**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('recordings/onset.zip'))
    parser.add_argument('--source-review', type=Path, default=Path('artifacts/onset_label_review_silence_20261110'))
    parser.add_argument('--beep-review', type=Path, default=Path('artifacts/onset_beep_review_v2_20261110'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_training_preview_20261110'))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f'Refusing to overwrite non-empty output directory: {args.out}')

    source_manifest = json.loads((args.source_review / 'review_manifest.json').read_text())
    beep_manifest = json.loads((args.beep_review / 'review_manifest.json').read_text())
    annotations = list(csv.DictReader((args.beep_review / 'annotations.csv').open()))
    chunks = list(csv.DictReader((args.source_review / 'chunks.csv').open()))
    annotation_map = {}
    for row in annotations:
        annotation_map.setdefault(row['group_id'], []).append(row)
    chunk_map = {row['chunk_id']: row for row in chunks}
    selected = []
    for category, refs in POSITIVE_GROUPS.items():
        for group, index in refs:
            row = annotation_map[group][index]
            if row['status'] != 'unverified':
                raise ValueError(f'Unexpected candidate status: {row}')
            selected.append({
                'label': 'positive_candidate', 'category': category, 'source_file': row['source_file'],
                'source_sha256': row['source_sha256'], 'time': float(row['start_s']),
                'notes': f'Candidate from {row["event_id"]}; timing/technique needs confirmation.',
            })

    for member, gap_indices in (('onset/AUpDownAscend.wav', (1, 6)),
                                ('onset/ELowUpDownAscend.wav', (3, 8))):
        gaps = source_manifest['recordings'][member]['silence_gaps_s']
        for index in gap_indices:
            start, end = gaps[index]
            selected.append({
                'label': 'negative_silence', 'category': 'clear_take_pause', 'source_file': member,
                'source_sha256': source_manifest['recordings'][member]['sha256'],
                'time': (float(start) + float(end)) / 2,
                'notes': 'Center of a long measured inter-take silence; no event marked.',
            })

    for index in (1, 5, 9):
        row = annotation_map['Slide5-7_000'][index]
        target = float(row['target_s'])
        selected.append({
            'label': 'negative_ringing', 'category': 'slide_target_sustain', 'source_file': row['source_file'],
            'source_sha256': row['source_sha256'], 'time': target + .35,
            'notes': 'After target-pitch arrival in the same ringing note; verify there is no new event here.',
        })

    for group, first_index, second_index in (('AUpDownAscend_002', 3, 4),
                                              ('ELowUpDownAscend_009', 6, 7),
                                              ('AUpDownAscend_006', 9, 10),
                                              ('ELowUpDownAscend_003', 10, 11)):
        left, right = annotation_map[group][first_index:second_index + 1]
        selected.append({
            'label': 'negative_ringing', 'category': 'between_strums', 'source_file': left['source_file'],
            'source_sha256': left['source_sha256'],
            'time': (float(left['start_s']) + float(right['start_s'])) / 2,
            'notes': 'Midpoint between consecutive candidate strums; verify no attack occurs at the center.',
        })

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'examples').mkdir()
    audio_cache = {}
    rows = []
    with ZipFile(args.archive) as source_zip:
        for number, item in enumerate(selected, 1):
            member = item['source_file']
            if member not in audio_cache:
                payload = source_zip.read(member)
                if sha256(payload) != item['source_sha256']:
                    raise ValueError(f'Source hash changed: {member}')
                audio, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
                gain = 10 ** (source_manifest['recordings'][member]['review_gain_db'] / 20)
                audio_cache[member] = audio.mean(axis=1) * gain, rate
            audio, rate = audio_cache[member]
            center = item['time']
            first = round((center - PREVIEW_PRE_S) * rate)
            last = round((center + PREVIEW_POST_S) * rate)
            clip = np.zeros(last - first, dtype=np.float32)
            src_first, src_last = max(0, first), min(len(audio), last)
            if src_last > src_first:
                clip[src_first - first:src_last - first] = audio[src_first:src_last]
            stereo = np.zeros((len(clip), 2), dtype=np.float32)
            stereo[:, 0] = clip
            anchor = round((center - (center - PREVIEW_PRE_S)) * rate)
            beep = tone(rate, 1200 if item['label'] == 'positive_candidate' else 700)
            beep_start = max(0, min(len(clip) - len(beep), anchor))
            stereo[beep_start:beep_start + len(beep), 1] = beep
            example_id = f'{number:02d}_{item["label"]}_{item["category"]}'
            filename = f'examples/{example_id}.wav'
            sf.write(args.out / filename, stereo, rate, subtype='PCM_24')
            rows.append({
                'example_id': example_id, 'label': item['label'], 'category': item['category'],
                'source_file': member, 'source_sha256': item['source_sha256'],
                'source_time_s': round(center, 6),
                'model_window_start_s': round(center - .1, 6),
                'model_window_end_s': round(center + .096, 6),
                'preview_wav': filename, 'status': 'preview_only_unverified', 'notes': item['notes'],
            })

    with (args.out / 'examples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'README.md').write_text(
        '# Onset Training Data Preview\n\n'
        'Preview only; no model training data has been finalized. Every example is unverified.\n\n'
        'Each WAV is 1.0 seconds: mono recording on the left, a label-anchor beep on the right. '
        'A 1200 Hz beep marks a positive candidate; a 700 Hz beep marks the center of a negative candidate. '
        'The proposed model window relative to the source time is -100 ms to +96 ms.\n\n'
        'Negatives include measured long silences, ringing-only slide tails, and midpoints between strum candidates. '
        'Check that negative windows do not contain a real onset. The G-string pull-off/hammer-on take is omitted: '
        'only 20 detector candidates exist for 31 described transitions. Handling-noise negatives are also absent '
        'from the supplied recordings.\n\n'
        'The event candidates are drawn from the v2 review sheet, but that sheet is still marked unverified. '
        'This small balanced sample is for listening and label-policy review, not for estimating model performance.\n'
    )
    (args.out / 'manifest.json').write_text(json.dumps({
        'source_review': str(args.source_review.resolve()), 'beep_review': str(args.beep_review.resolve()),
        'archive_sha256': source_manifest['archive_sha256'], 'examples': len(rows),
        'counts': {label: sum(row['label'] == label for row in rows) for label in sorted({row['label'] for row in rows})},
        'channels': {'left': 'normalized mono recording', 'right': '1200 Hz positive candidate; 700 Hz negative anchor'},
        'source_beep_method': beep_manifest['method'],
        'training_started': False,
        'excluded': {'G-string transitions': 'candidate set is incomplete (20 vs 31 expected)',
                     'handling noise': 'no separately labelled examples in supplied recordings'},
    }, indent=2))
    print(f'Prepared {len(rows)} preview examples: {args.out.resolve()}')


if __name__ == '__main__':
    main()