#!/usr/bin/env python3
"""Compare 8/16/32 trailing-frame CNNs on timestamp-labelled performances."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import soundfile as sf

from fft_chroma import FFT_SIZE, HOP, RATE, causal_chroma
from gen_performances import targets_at
import train_notes_cnn as trainer


def load_sequences(dataset, cache_dir):
    with (dataset / 'performances.csv').open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    if not manifest:
        raise ValueError('Empty performance manifest')
    ids, seen_audio, result = set(), set(), []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for row in manifest:
        if row['id'] in ids or row['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Duplicate performance ID or invalid split')
        ids.add(row['id'])
        path = dataset / row['wav']
        audio_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if audio_hash != row['wav_sha256'] or audio_hash in seen_audio:
            raise ValueError(f'Changed or duplicate performance audio: {path}')
        seen_audio.add(audio_hash)
        annotation_bytes = (dataset / row['annotation']).read_bytes()
        metadata = json.loads(annotation_bytes)
        fingerprint = hashlib.sha256(annotation_bytes + audio_hash.encode() + b'causal-4096-320-v1').hexdigest()
        cache_path = cache_dir / f"{row['id']}-{fingerprint}.npz"
        if cache_path.exists():
            with np.load(cache_path) as cache:
                ends, features, targets = cache['ends'], cache['features'], cache['targets']
        else:
            audio, sr = sf.read(path, dtype='float32')
            if sr != RATE or audio.ndim != 1:
                raise ValueError(f'Expected mono {RATE} Hz: {path}')
            ends, features = causal_chroma(audio)
            targets = targets_at(metadata['events'], ends)
            np.savez_compressed(cache_path, ends=ends, features=features, targets=targets)
        if len(ends) < 32:
            raise ValueError('Performance is too short for the common 32-frame warmup')
        valid = np.ones(len(ends), dtype=bool)
        if 'valid_intervals' in metadata:
            valid[:] = False
            times = (ends-1)/RATE
            for start, end in metadata['valid_intervals']:
                valid |= (times >= start) & (times < end)
        result.append({**row, 'domain': row.get('domain', 'synthetic'), 'ends': ends,
                       'features': features, 'targets': targets, 'valid': valid})
    if {row['split'] for row in result} != {'train', 'validation', 'test'}:
        raise ValueError('Need independent train, validation and test performances')
    return result


def arrays(sequences, split, frames, stride):
    features, targets = [], []
    for sequence in sequences:
        if sequence['split'] != split:
            continue
        valid = sequence.get('valid')
        for index in range(31, len(sequence['ends']), stride):
            if valid is not None and not valid[index]:
                continue
            features.append(sequence['features'][index-frames+1:index+1])
            targets.append(sequence['targets'][index])
    if not features:
        raise ValueError(f'Empty {split} partition')
    return np.stack(features), np.stack(targets)


def scores(truth, predicted):
    truth, predicted = truth > .5, np.asarray(predicted, dtype=bool)
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    precision = tp / max(tp+fp, 1)
    recall = tp / max(tp+fn, 1)
    return {'windows': len(truth), 'exact_set': float(np.mean(np.all(truth == predicted, axis=1))),
            'precision': precision, 'recall': recall,
            'f1': 2*precision*recall / max(precision+recall, 1e-12)}


def transitions(times, truth, predicted, rising):
    matches = []
    missed = 0
    false = 0
    for pc in range(12):
        target_edges = np.diff(truth[:, pc].astype(int))
        predicted_edges = np.diff(predicted[:, pc].astype(int))
        sign = 1 if rising else -1
        targets = times[1:][target_edges == sign]
        candidates = list(times[1:][predicted_edges == sign])
        for event in targets:
            options = [(abs(candidate-event), index) for index, candidate in enumerate(candidates)
                       if abs(candidate-event) <= .8]
            if not options:
                missed += 1
                continue
            _, index = min(options)
            matches.append(float((candidates.pop(index)-event)*1000))
        false += len(candidates)
    return matches, missed, false


def evaluate_continuous(sequences, frames, predict, threshold, split='test'):
    all_truth, all_predicted, transition_mask = [], [], []
    domains = []
    delay = {'onset': [], 'release': []}
    counts = {'onset': [0, 0], 'release': [0, 0]}
    for sequence in sequences:
        if sequence['split'] != split:
            continue
        indices = np.arange(31, len(sequence['ends']))
        features = np.stack([sequence['features'][index-frames+1:index+1] for index in indices])
        predicted = trainer.sigmoid(predict(features)) >= threshold
        truth = sequence['targets'][indices] > .5
        times = sequence['ends'][indices] / RATE
        changes = np.r_[False, np.any(truth[1:] != truth[:-1], axis=1)]
        mask = np.convolve(changes.astype(int), np.ones(15, dtype=int), mode='full')[:len(changes)] > 0
        valid = sequence['valid'][indices]
        all_truth.append(truth[valid])
        all_predicted.append(predicted[valid])
        transition_mask.append(mask[valid])
        domains.extend([sequence['domain']] * int(valid.sum()))
        if sequence['domain'] not in ('synthetic', 'sampled'):
            continue
        for name, rising in [('onset', True), ('release', False)]:
            matched, missed, false = transitions(times, truth, predicted, rising)
            delay[name].extend(matched)
            counts[name][0] += missed
            counts[name][1] += false
    truth, predicted, mask = np.concatenate(all_truth), np.concatenate(all_predicted), np.concatenate(transition_mask)
    metrics = {'all': scores(truth, predicted)}
    for domain in sorted(set(domains)):
        selected = np.asarray(domains) == domain
        metrics[domain] = scores(truth[selected], predicted[selected])
    for name, selected in [('transition_300ms', mask), ('stable', ~mask)]:
        metrics[name] = scores(truth[selected], predicted[selected]) if selected.any() else None
    for name, values in delay.items():
        metrics[name] = {'matched': len(values), 'missed': counts[name][0], 'unmatched_predictions': counts[name][1],
                         'median_delay_ms': float(np.median(values)) if values else None,
                         'p90_delay_ms': float(np.percentile(values, 90)) if values else None}
    return metrics


def train_one(sequences, frames, out, epochs, stride, seed):
    import tensorflow as tf
    trainer.tf = tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    out.mkdir(parents=True, exist_ok=False)
    train_x, train_y = arrays(sequences, 'train', frames, stride)
    val_x, val_y = arrays(sequences, 'validation', frames, stride)
    test_x, test_y = arrays(sequences, 'test', frames, stride)
    np.save(out / 'x_test.npy', test_x)
    np.save(out / 'y_test.npy', test_y)
    model = trainer.build_model((frames, 12, 1), 2, 'pitch')
    print(f'{frames} frames: {len(train_x)} train / {len(val_x)} validation / {len(test_x)} test', flush=True)
    history = model.fit(train_x, train_y, validation_data=(val_x, val_y), epochs=epochs,
                        batch_size=64, shuffle=True, verbose=2, callbacks=[
                            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=8, min_lr=5e-5),
                            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)])
    model.save(out / 'note_cnn_float.keras')
    threshold = float(trainer.best_threshold(val_y, trainer.sigmoid(model.predict(val_x, verbose=0))))
    converter = trainer.converter_for_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    calibration = train_x[np.random.default_rng(seed).choice(len(train_x), min(1000, len(train_x)), replace=False)]
    converter.representative_dataset = lambda: ([sample[None].astype(np.float32)] for sample in calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type, converter.inference_output_type = tf.int8, tf.int8
    model_path = out / 'note_cnn_int8.tflite'
    model_path.write_bytes(converter.convert())
    val_logits, inp, output = trainer.tflite_logits(model_path, val_x)
    threshold = float(trainer.best_threshold(val_y, trainer.sigmoid(val_logits)))
    def predict(features):
        return trainer.tflite_logits(model_path, features)[0]
    metrics = evaluate_continuous(sequences, frames, predict, threshold)
    validation_metrics = scores(val_y, trainer.sigmoid(val_logits) >= threshold)
    metadata = {'frames': frames, 'feature': 'causal_fft_chroma', 'outputs': trainer.NOTE_NAMES,
                'probability_threshold': threshold, 'logit_threshold': float(np.log(threshold/(1-threshold))),
                'input_quantization': [float(value) for value in inp['quantization']],
                'output_quantization': [float(value) for value in output['quantization']],
                'label_time': 'last input audio sample', 'history_support_ms': (FFT_SIZE+(frames-1)*HOP)/RATE*1000,
                'seed': seed, 'sample_stride_frames': stride}
    (out / 'postprocess.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    (out / 'validation_metrics.json').write_text(json.dumps(validation_metrics, indent=2)+'\n')
    (out / 'history.json').write_text(json.dumps(history.history, indent=2)+'\n')
    trainer.write_axon_yaml(out, ['sequence'] * len(test_x))
    config = out / 'axon_compile.yaml'
    config.write_text(config.read_text().replace('float_model: note_cnn_float.h5', 'float_model: null'))
    print(json.dumps({'frames': frames, 'int8_test': metrics}, indent=2), flush=True)
    return {'frames': frames, 'validation': validation_metrics, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('artifacts/sequence_candidates'))
    parser.add_argument('--frames', type=int, nargs='+', choices=[8, 16, 32], default=[8, 16, 32])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--stride', type=int, default=5, help='training windows every N 20 ms frames; evaluation always 20 ms')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prepare-only', action='store_true', help='cache features and validate splits; do not train')
    args = parser.parse_args()
    if args.stride < 1 or args.epochs < 1:
        parser.error('stride and epochs must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    sequences = load_sequences(args.dataset, args.out / 'feature_cache')
    split = [{key: row[key] for key in ('id', 'split', 'wav', 'wav_sha256', 'domain')} for row in sequences]
    split_path = args.out / 'split.json'
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        parser.error('output directory belongs to a different dataset; choose a new output path')
    split_path.write_text(json.dumps(split, indent=2)+'\n')
    for name in ('train', 'validation', 'test'):
        print(name, [row['id'] for row in sequences if row['split'] == name], flush=True)
    if args.prepare_only:
        return
    results = []
    for frames in args.frames:
        candidate = args.out / f'frames_{frames}'
        if (candidate / 'metrics.json').exists() and (candidate / 'validation_metrics.json').exists():
            results.append({'frames': frames,
                            'validation': json.loads((candidate / 'validation_metrics.json').read_text()),
                            **json.loads((candidate / 'metrics.json').read_text())})
            print(f'Reusing completed {frames}-frame candidate', flush=True)
        else:
            results.append(train_one(sequences, frames, candidate, args.epochs, args.stride, args.seed))
    (args.out / 'comparison.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()