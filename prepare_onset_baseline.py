"""Freeze the user-approved no-slide onset experiment without modifying older packs."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from prepare_onset_training_data import RATE, audio_window, digest, rows, write_rows
from preview_negative_onsets import load_source


def prepare(out):
    if out.exists():
        raise ValueError(f'Refusing to overwrite {out}')
    original = Path('artifacts/onset_combined_data_v3_20261110')
    review = Path('artifacts/negative_context_review_20261113')
    natural_review = Path('artifacts/onset2_label_review_20261112_v12')
    examples, windows, provenance = [], [], {}
    source_cache = {}

    def source(source_id, expected_hash):
        if source_id not in source_cache:
            mono, rate, actual_hash = load_source(source_id)
            if len(source_cache) >= 4:
                source_cache.pop(next(iter(source_cache)))
            source_cache[source_id] = (resample_poly(mono, RATE, rate).astype(np.float32), actual_hash)
        audio, actual_hash = source_cache[source_id]
        if actual_hash != expected_hash:
            raise ValueError(f'Changed source: {source_id}')
        return audio

    def pin(path):
        with path.open('rb') as stream:
            provenance[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()

    def append(row, window, pack, status):
        source_id = row['source_id']
        if row['split'] not in ('train', 'validation') or 'slide' in source_id.lower():
            raise ValueError(f'Ineligible baseline source: {source_id}')
        expected = audio_window(source(source_id, row['source_sha256']), float(row['center_s']))
        np.testing.assert_array_equal(window, expected)
        examples.append({key: row.get(key, '') for key in (
            'source_id', 'source_sha256', 'group', 'split', 'center_s', 'label', 'category', 'event_id')}
            | {'example_id': len(examples), 'status': status, 'origin_pack': str(pack),
               'origin_example_id': row.get('example_id', row.get('review_id', ''))})
        windows.append(window)

    packs = [original, Path('artifacts/onset2_singlepick_approved_20261112'),
             Path('artifacts/onset2_updownstrums_approved_20261112')]
    for pack in packs:
        print('Checking positive pack', pack, flush=True)
        for filename in ('examples.csv', 'windows.npz', 'manifest.json'):
            pin(pack / filename)
        pack_rows = rows(pack / 'examples.csv')
        with np.load(pack / 'windows.npz', allow_pickle=False) as saved:
            pack_audio = saved['audio']
            if len(pack_rows) != len(pack_audio):
                raise ValueError(f'Row/audio mismatch: {pack}')
            for index, row in enumerate(pack_rows):
                if row['split'] not in ('train', 'validation') or row['label'] != '1' or 'slide' in row['source_id'].lower():
                    continue
                append(row, pack_audio[index], pack, 'reviewed_positive')

    natural_id = 'recordings/onset2.zip!onset2/natural.wav'
    pin(natural_review / 'annotations.csv')
    pin(natural_review / 'review_manifest.json')
    natural_rows = [row for row in rows(natural_review / 'annotations.csv')
                    if row['source_file'] == 'onset2/natural.wav']
    for row in natural_rows:
        center = float(row['start_s'])
        audio = source(natural_id, row['source_sha256'])
        if not .1 <= center <= len(audio) / RATE - .096:
            raise ValueError('Natural crop crosses source boundary')
        annotation = {'source_id': natural_id, 'source_sha256': row['source_sha256'],
                      'group': 'onset2:onset2/natural.wav', 'split': 'train', 'center_s': center,
                      'label': '1', 'category': 'onset', 'event_id': row['event_id']}
        append(annotation, audio_window(audio, center), natural_review, 'reviewed_positive')
    if len(natural_rows) != 125:
        raise ValueError('Approved natural review count changed')

    for filename in ('review.csv', 'candidate_windows.npz', 'manifest.json',
                     'negative_candidates_with_context.wav'):
        pin(review / filename)
    negative_rows = rows(review / 'review.csv')
    if len(negative_rows) != 540:
        raise ValueError('Approved negative review count changed')
    with np.load(review / 'candidate_windows.npz', allow_pickle=False) as saved:
        negative_audio, review_ids = saved['audio'], saved['review_id']
        if len(negative_audio) != len(negative_rows):
            raise ValueError('Negative row/audio mismatch')
        for index, row in enumerate(negative_rows):
            if str(review_ids[index]) != row['review_id']:
                raise ValueError('Negative review order changed')
            append(row | {'label': '0', 'event_id': row['review_id']}, negative_audio[index],
                   review, 'reviewed_negative')

    groups, hashes = defaultdict(set), defaultdict(set)
    for row in examples:
        groups[row['group']].add(row['split'])
        hashes[row['source_sha256']].add(row['split'])
    if any(len(splits) != 1 for splits in list(groups.values()) + list(hashes.values())):
        raise ValueError('Source/group leakage across splits')
    actual_validation = [(row['source_id'], float(row['center_s']), str(row['label']))
                         for row in examples if row['split'] == 'validation']
    expected_validation = [(row['source_id'], float(row['center_s']), row['label'])
                           for row in rows(original / 'examples.csv') if row['split'] == 'validation']
    if sorted(actual_validation) != sorted(expected_validation):
        raise ValueError('Historical validation membership changed')
    for split in ('train', 'validation'):
        if {str(row['label']) for row in examples if row['split'] == split} != {'0', '1'}:
            raise ValueError(f'Missing class in {split}')
    if len({(row['source_sha256'], round(float(row['center_s']) * RATE)) for row in examples}) != len(examples):
        raise ValueError('Duplicate crop centers')

    limitations = ('Development baseline, not an independent streaming test. Historical validation consists '
                   'of 80 positive and 80 reviewed negative crops; no independent new-technique/noise '
                   'validation. New recordings and annotation heuristics were used during development. '
                   'Approval is by listening rather than sample-accurate event annotation. '
                   'No NPU compilation, firmware changes, or device latency measurements.')
    manifest = {
        'experiment': 'no_slides_baseline', 'approval_date': '2026-11-13',
        'approval': 'User: it sounds good. Let\'s start with the training. '
                    'Approves the 540-candidate negative preview. Natural full v12 previously approved '
                    'and explicitly reported to contain no slides; singlepick and updownstrums approvals retained.',
        'examples_by_split_label': dict(Counter(f'{row["split"]}/{row["label"]}' for row in examples)),
        'window': {'sample_rate': RATE, 'pre_s': .1, 'post_s': .096},
        'excluded_sources': ['recordings/onset.zip!onset/Slide5-7.wav',
                             'recordings/onset2.zip!onset2/chordslides.wav', 'all reserved_test sources'],
        'negative_policy': 'All 540 reviewed candidates approved; raw unamplified audio only. '
                           'Entire quietnoise and ringmute recordings train-only. No inferred negatives '
                           'from unlabeled positive performances. Original review pack remains unchanged.',
        'comparison_contract': 'Later +slide experiment must retain these exact negatives, validation rows, '
                               'source groups, features, architecture, seeds and optimizer settings. '
                               'Add approved slide positives only to training.',
        'training_configuration': {'seeds': [42, 43, 44], 'epochs': 40, 'batch_size': 64,
                                   'optimizer': 'Adam', 'learning_rate': .001,
                                   'early_stop_patience': 6, 'lr_plateau_patience': 3},
        'limitations': limitations, 'input_sha256': provenance,
    }
    out.mkdir(parents=True)
    write_rows(out / 'examples.csv', examples)
    np.savez_compressed(out / 'windows.npz', audio=np.stack(windows),
                        labels=np.array([int(row['label']) for row in examples], dtype=np.int8),
                        split=np.array([row['split'] for row in examples]), sample_rate=RATE)
    manifest['frozen_sha256'] = {name: digest((out / name).read_bytes())
                               for name in ('examples.csv', 'windows.npz')}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({key: manifest[key] for key in ('experiment', 'examples_by_split_label', 'frozen_sha256')}, indent=2))
    print('Saved', out.resolve())


if __name__ == '__main__':
    prepare(Path('artifacts/onset_no_slides_data_20261113'))