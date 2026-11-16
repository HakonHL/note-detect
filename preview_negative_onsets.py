"""Build a continuous, unapproved negative-onset listening review with two-second contexts."""

import argparse
import csv
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from prepare_onset_label_review import combined_onset_candidates
from prepare_onset_training_data import RATE, audio_window, digest, rows, write_rows


def load_source(source_id):
    if '!' in source_id:
        archive_path, member = source_id.split('!', 1)
        with ZipFile(archive_path) as archive:
            payload = archive.read(member)
    else:
        payload = Path(source_id).read_bytes()
    stereo, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
    mono = stereo.mean(axis=1)
    return mono, rate, digest(payload)


def context(audio, center):
    first = round(center * RATE) - RATE
    last = first + 2 * RATE
    left, right = max(0, first), min(len(audio), last)
    result = np.zeros(2 * RATE, dtype=np.float32)
    if right > left:
        result[left - first:right - first] = audio[left:right]
    return result, max(0, -first) / RATE, max(0, last - len(audio)) / RATE


def prepare(dataset, out):
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    candidates = []
    cache = {}
    def source(source_id):
        if source_id not in cache:
            mono, rate, source_hash = load_source(source_id)
            resampled = resample_poly(mono, RATE, rate).astype(np.float32)
            gain = min(100., .8 / max(float(np.max(np.abs(resampled))), 1e-12))
            cache[source_id] = (resampled, source_hash, gain)
        return cache[source_id]
    for row in rows(dataset / 'examples.csv'):
        if row['label'] != '0' or row['split'] not in ('train', 'validation') or 'Slide5-7' in row['source_id']:
            continue
        _, source_hash, _ = source(row['source_id'])
        if source_hash != row['source_sha256']:
            raise ValueError(f'Source changed: {row["source_id"]}')
        candidates.append({'source_id': row['source_id'], 'source_sha256': source_hash,
                           'group': row['group'], 'split': row['split'], 'center_s': float(row['center_s']),
                           'category': row['category'], 'original_example_id': row['example_id'],
                           'basis': 'Historical automatically guarded sustain candidate; requires listening audit.'})
    quiet_id = 'recordings/onset2.zip!onset2/quietnoise.wav'
    quiet, quiet_hash, _ = source(quiet_id)
    grid = list(np.arange(1., len(quiet) / RATE - 1. + 1e-9, 2.))
    detected = combined_onset_candidates(quiet, RATE)
    quiet_times = [(float(time), 'quietnoise_context') for time in grid]
    for time, _ in detected:
        if all(abs(time - other) >= .1 for other, _ in quiet_times):
            quiet_times.append((time, 'quietnoise_detector_trigger'))
    for time, category in sorted(quiet_times):
        candidates.append({'source_id': quiet_id, 'source_sha256': quiet_hash,
                           'group': 'onset2:onset2/quietnoise.wav', 'split': 'train', 'center_s': time,
                           'category': category, 'original_example_id': '',
                           'basis': 'User reports no intended musical events throughout quietnoise; candidate crop still pending review.'})
    feedback_path = Path('artifacts/onset2_ringmute_feedback_20261112.json')
    feedback = json.loads(feedback_path.read_text())
    ring_id = 'recordings/onset2.zip!onset2/ringmute.wav'
    _, ring_hash, _ = source(ring_id)
    for event in feedback['events']:
        if event['status'] == 'excluded_from_positive_labels':
            candidates.append({'source_id': ring_id, 'source_sha256': ring_hash,
                               'group': 'onset2:onset2/ringmute.wav', 'split': 'train',
                               'center_s': event['source_time_s'], 'category': 'confirmed_false_trigger',
                               'original_example_id': event['event_id'],
                               'basis': event['user_feedback'] + ' Negative crop not yet audited.'})
    out.mkdir(parents=True)
    review_rows, windows = [], []
    beep = .3 * np.hanning(round(.025 * RATE)) * np.sin(2 * np.pi * 1200 * np.arange(round(.025 * RATE)) / RATE)
    with sf.SoundFile(out / 'negative_candidates_with_context.wav', 'w', samplerate=RATE,
                      channels=2, subtype='PCM_24') as stream:
        for index, candidate in enumerate(candidates):
            audio, _, gain = source(candidate['source_id'])
            segment, padded_before, padded_after = context(audio, candidate['center_s'])
            stereo = np.zeros((2 * RATE, 2), dtype=np.float32)
            stereo[:, 0] = segment * gain
            stereo[RATE:RATE + len(beep), 1] = beep
            if np.max(np.abs(stereo)) >= 1:
                raise ValueError('Listening audio would clip')
            stream.write(stereo)
            windows.append(audio_window(audio, candidate['center_s']))
            review_rows.append({'review_id': f'N{index + 1:04d}',
                                'preview_start_s': 2 * index, 'preview_beep_s': 2 * index + 1,
                                'preview_end_s': 2 * index + 2, **candidate,
                                'context_start_s': candidate['center_s'] - 1,
                                'context_end_s': candidate['center_s'] + 1,
                                'padded_before_s': padded_before, 'padded_after_s': padded_after,
                                'review_gain': gain, 'training_window_start_s': candidate['center_s'] - .1,
                                'training_window_end_s': candidate['center_s'] + .096,
                                'proposed_label': 0, 'label': '', 'status': 'unverified',
                                'eligible_for_training': False, 'reviewer_notes': ''})
    write_rows(out / 'review.csv', review_rows)
    np.savez_compressed(out / 'candidate_windows.npz', audio=np.stack(windows), sample_rate=RATE,
                        review_id=np.array([row['review_id'] for row in review_rows]))
    manifest = {
        'purpose': 'Listening audit of proposed no-new-event crops; not an approved training dataset.',
        'candidate_count': len(review_rows), 'duration_s': len(review_rows) * 2,
        'category_counts': dict(Counter(row['category'] for row in review_rows)),
        'split_counts': dict(Counter(row['split'] for row in review_rows)),
        'source_dataset': str(dataset.resolve()),
        'source_examples_sha256': digest((dataset / 'examples.csv').read_bytes()),
        'ringmute_feedback_sha256': digest(feedback_path.read_bytes()),
        'channels': 'Normal speed, guitar left at constant gain per source, beep right. '
                    'Each two-second segment has a 25ms 1200Hz beep starting exactly one second in.',
        'review_policy': 'Assess whether a new musical event occurs at the beep, especially in the '
                         '100ms-before/96ms-after training crop. Sustained notes and attacks elsewhere '
                         'in the two-second context do not automatically invalidate the center. '
                         'Labels remain blank; no candidate is eligible until reviewed. '
                         'Slide source and reserved-test sources excluded. No automatic negatives from approved performances.',
        'padding': 'Unavailable context at individual source-file boundaries is zero padded and recorded per row; '
                   'not represented as recorded silence. Joins occur every two seconds with no added gap.',
        'padded_candidates': sum(row['padded_before_s'] > 0 or row['padded_after_s'] > 0 for row in review_rows),
        'raw_windows': 'candidate_windows.npz stores unamplified 16kHz mono 100ms-pre/96ms-post audio, '
                       'without assigned training labels. Listening gain and beeps never enter these crops.',
        'quietnoise_detection': 'Detector run on actual noise audio, without the annotation-pack quietnoise bypass.',
        'training_started': False,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print('Saved', out.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('artifacts/onset_combined_data_v3_20261110'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/negative_context_review_20261113'))
    args = parser.parse_args()
    prepare(args.dataset, args.out)