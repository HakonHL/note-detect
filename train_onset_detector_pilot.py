#!/usr/bin/env python3
"""Train a bounded binary onset-event classifier on the prepared source-grouped pilot."""

import argparse
import csv
import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np

from event_midi_prototype import event_features


def metrics(truth, probability, threshold):
    predicted = probability >= threshold
    tp = int(np.sum(predicted & truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {'threshold': float(threshold), 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / max(precision + recall, 1e-12)}


def prepare_features(data_path, examples_path, post_ms=96):
    examples = list(csv.DictReader(Path(examples_path).open()))
    saved = np.load(data_path, allow_pickle=False)
    audio = saved['audio']
    indices = [index for index, row in enumerate(examples) if row['split'] in ('train', 'validation')]
    expected_shape = event_features(audio[indices[0]], .1, post_ms=post_ms).shape
    x = np.empty((len(indices), *expected_shape), dtype=np.float32)
    metadata = []
    for output_index, source_index in enumerate(indices):
        row = examples[source_index]
        features = event_features(audio[source_index], .1, post_ms=post_ms)
        if features.shape != expected_shape:
            raise ValueError(f'Unexpected feature shape for example {row["example_id"]}: {features.shape}')
        x[output_index] = features
        metadata.append(row)
    return x, np.array([int(row['label']) for row in metadata], dtype=np.float32), metadata


def build_model(tf, input_shape=(25, 97, 3)):
    inputs = tf.keras.Input(input_shape)
    hidden = inputs
    for filters in (8, 16, 24):
        hidden = tf.keras.layers.Conv2D(filters, (3, 3), padding='same', activation='relu')(hidden)
        hidden = tf.keras.layers.MaxPooling2D((2, 2))(hidden)
    hidden = tf.keras.layers.Flatten()(hidden)
    hidden = tf.keras.layers.Dense(32, activation='relu')(hidden)
    hidden = tf.keras.layers.Dropout(.25)(hidden)
    output = tf.keras.layers.Dense(1)(hidden)
    model = tf.keras.Model(inputs, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def run(data_dir, output, seeds, epochs, post_ms=96):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Refusing to overwrite {output}')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    x, y, metadata = prepare_features(data_dir / 'windows.npz', data_dir / 'examples.csv', post_ms=post_ms)
    split = np.array([row['split'] for row in metadata])
    train_mask, val_mask = split == 'train', split == 'validation'
    train_x, train_y = x[train_mask], y[train_mask]
    val_x, val_y = x[val_mask], y[val_mask]
    val_meta = [row for row, selected in zip(metadata, val_mask) if selected]
    if not len(train_y) or not len(val_y) or len(np.unique(train_y)) != 2 or len(np.unique(val_y)) != 2:
        raise ValueError('Pilot requires both labels in train and validation splits')
    counts = np.bincount(train_y.astype(int), minlength=2)
    sample_weight = np.where(train_y > .5, len(train_y) / (2 * counts[1]), len(train_y) / (2 * counts[0]))
    output.mkdir(parents=True, exist_ok=True)
    scores, histories = {}, {}
    thresholds = np.round(np.arange(.1, .901, .05), 2)
    for seed in seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build_model(tf, input_shape=train_x.shape[1:])
        history = model.fit(
            train_x, train_y, sample_weight=sample_weight,
            validation_data=(val_x, val_y), batch_size=64, epochs=epochs, shuffle=True, verbose=2,
            callbacks=[tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, factor=.5),
                       tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)],
        )
        logits = model.predict(val_x, batch_size=64, verbose=0).reshape(-1)
        probability = 1 / (1 + np.exp(-logits))
        candidates = [metrics(val_y.astype(bool), probability, threshold) for threshold in thresholds]
        selected = max(candidates, key=lambda result: (result['f1'], result['precision'], result['threshold']))
        per_category = {}
        for category in sorted({row['category'] for row in val_meta}):
            indexes = np.array([row['category'] == category for row in val_meta])
            per_category[category] = metrics(val_y[indexes].astype(bool), probability[indexes], selected['threshold'])
        model.save(output / f'float_seed{seed}.keras')
        scores[str(seed)] = {'epochs': len(history.history['loss']),
                             'best_epoch': int(np.argmin(history.history['val_loss']) + 1),
                             'selected_validation': selected,
                             'validation_at_0.5': metrics(val_y.astype(bool), probability, .5),
                             'validation_by_category': per_category}
        histories[str(seed)] = history.history
        print('SEED', seed, json.dumps(scores[str(seed)]), flush=True)
        del model, history, logits, probability
        tf.keras.backend.clear_session()
        gc.collect()
    output_manifest = {
        'dataset': str(data_dir.resolve()), 'seeds': list(seeds),
        'train_examples': int(train_mask.sum()), 'validation_examples': int(val_mask.sum()),
        'train_labels': dict(Counter(map(int, train_y))), 'validation_labels': dict(Counter(map(int, val_y))),
        'validation_groups': sorted({row['group'] for row, include in zip(metadata, val_mask) if include}),
        'training_groups': sorted({row['group'] for row, include in zip(metadata, train_mask) if include}),
        'input': {'sample_rate_hz': 16000, 'pre_ms': 100, 'post_ms': post_ms,
                  'shape': list(train_x.shape[1:]), 'features': 'event_midi_prototype.event_features'},
        'architecture': 'single sigmoid logit CNN; Conv2D widths 8/16/24 with pooling; Dense32; Dropout0.25',
        'selection': 'validation F1, precision and threshold tie-break only; reserved test not loaded or evaluated',
        'limitations': json.loads((data_dir / 'manifest.json').read_text()).get('limitations')
                   if (data_dir / 'manifest.json').exists() else
                   'Pilot only. New strum/slide/pull-off/hammer-on sources are training-only; '
                       'validation covers two historical A/C/D recordings. No handling-noise negatives, '
                       'NPU compilation, or device latency/recall validation.',
        'scores': scores,
    }
    (output / 'scores.json').write_text(json.dumps(output_manifest, indent=2))
    (output / 'history.json').write_text(json.dumps(histories, indent=2))
    print('Saved', output.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('artifacts/onset_combined_data_v3_20261110'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_detector_pilot_20261110'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--post-ms', type=int, default=96)
    args = parser.parse_args()
    run(args.data, args.out, args.seeds, args.epochs, post_ms=args.post_ms)


if __name__ == '__main__':
    main()