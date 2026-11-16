#!/usr/bin/env python3
"""Quantize a twelve-class pitch model to int8, compare it with the float model and
write an Axon compiler configuration with reference test vectors."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import yaml

import train_acd_events as events
import train_all_events as allev
from train_acd_events import band_features, event_window, load_noise, to_input

SPLIT_SEED = 20261029  # train_all_events --seed default used by the milder run
VALIDATION_EVENTS, TRAIN_EVENTS = 3664, 29300


def pools():
    pool, test, _ = allev.split()
    _, test_sets = allev.chord_set_partition(pool + test)
    rng = np.random.default_rng(SPLIT_SEED)
    clips = sorted({p['id'].rsplit('#', 1)[0] for p in pool})
    validation_clips = {clip for clip in clips if rng.random() < .2}
    train_pool = [p for p in pool if p['id'].rsplit('#', 1)[0] not in validation_clips]
    val_pool = [p for p in pool if p['id'].rsplit('#', 1)[0] in validation_clips]
    return train_pool, val_pool, test_sets


def converter_for(tf, model):
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    @tf.function(input_signature=[tf.TensorSpec([1, *model.input_shape[1:]], tf.float32, name='pitch_window')])
    def infer(window):
        return model(window, training=False)

    return tf.lite.TFLiteConverter.from_concrete_functions(
        [convert_variables_to_constants_v2(infer.get_concrete_function())])


def int8_logits(path, x):
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    in_scale, in_zero = inp['quantization']
    out_scale, out_zero = out['quantization']
    result = np.empty((len(x), out['shape'][-1]), np.float32)
    for i, sample in enumerate(x):
        q = np.clip(np.round(sample / in_scale + in_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp['index'], q[None])
        interpreter.invoke()
        result[i] = (interpreter.get_tensor(out['index'])[0].astype(np.float32) - out_zero) * out_scale
    return result, inp, out


def sigmoid(logits):
    return 1 / (1 + np.exp(-logits))


def select_threshold(probability, labels):
    truth, known = labels > .5, labels >= 0
    return min(allev.THRESHOLDS, key=lambda t: (
        allev.error_diagnostics(probability, t, labels)['mean_weighted_error'],
        -np.mean(np.all(((probability >= t) == truth) | ~known, axis=1))))


def compare(name, float_logits, quant_logits, labels, float_threshold, quant_threshold):
    p_float, p_quant = sigmoid(float_logits), sigmoid(quant_logits)
    same = (p_float >= float_threshold) == (p_quant >= float_threshold)
    result = {'events': len(labels),
              'max_abs_logit_difference': float(np.abs(float_logits - quant_logits).max()),
              'mean_abs_logit_difference': float(np.abs(float_logits - quant_logits).mean()),
              'decision_agreement_at_float_threshold': float(same.mean()),
              'events_with_any_changed_decision': int((~same.all(1)).sum()),
              'float': allev.error_diagnostics(p_float, float_threshold, labels),
              'int8_at_float_threshold': allev.error_diagnostics(p_quant, float_threshold, labels),
              'int8_at_int8_validation_threshold': allev.error_diagnostics(p_quant, quant_threshold, labels)}
    print(name, json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}), flush=True)
    for key in ('float', 'int8_at_float_threshold', 'int8_at_int8_validation_threshold'):
        r = result[key]
        print(f'  {key}: false {r["false_notes"]} missing {r["missing_notes"]} precision {r["precision"]:.4f} '
              f'recall {r["recall"]:.4f} weighted {r["mean_weighted_error"]:.5f}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('artifacts/all_events_common_harmony_milder_asymmetric_20261109'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=Path('artifacts/pitch_axon_milder_seed42_20261110'))
    parser.add_argument('--calibration-events', type=int, default=1000)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f'Choose a new output directory: {args.out}')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    run_report = json.loads((args.run / 'scores.json').read_text())
    seed_report = run_report['seeds'][str(args.seed)]
    assert run_report['features'] == allev.FEATURES and run_report['post_ms'] == allev.POST_MS
    model = tf.keras.models.load_model(args.run / f'float_seed{args.seed}.keras', compile=False)
    assert model.input_shape == (None, 24, 96, 1) and model.output_shape == (None, 12)

    train_pool, val_pool, test_sets = pools()
    events.CLASS_BALANCED = True
    noise = load_noise('train')
    # Same generator, seed and pool as the original validation split, so the float score must reproduce.
    val_levels, val_labels, _, _ = allev.make_harmony_set(np.random.default_rng(SPLIT_SEED + 401), val_pool,
                                                          VALIDATION_EVENTS, 2, [0], noise, test_sets)
    # Training-distribution calibration from training notes only (fresh seed, no augmentation).
    calibration_levels = allev.make_harmony_set(np.random.default_rng(SPLIT_SEED + 900), train_pool,
                                                args.calibration_events, 1, [0, 1, 2], noise, test_sets)[0]
    del train_pool, val_pool, noise
    val_x, calibration_x = to_input(val_levels), to_input(calibration_levels)

    float_threshold = seed_report['threshold']
    val_float = model(val_x, training=False).numpy()
    reproduced = allev.error_diagnostics(sigmoid(val_float), float_threshold, val_labels)['mean_weighted_error']
    expected = seed_report['validation_errors']['mean_weighted_error']
    print(f'validation weighted error reproduced {reproduced:.6f} (saved {expected:.6f})', flush=True)
    if abs(reproduced - expected) > 1e-5:
        raise RuntimeError('Validation set did not reproduce the training run')

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'pitch_cnn_float.tflite').write_bytes(converter_for(tf, model).convert())
    converter = converter_for(tf, model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([sample[None]] for sample in calibration_x)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_path = args.out / 'pitch_cnn_int8.tflite'
    int8_path.write_bytes(converter.convert())

    val_quant, inp, out = int8_logits(int8_path, val_x)
    quant_threshold = float(select_threshold(sigmoid(val_quant), val_labels))
    test_data = np.load(allev.TEST)
    test_x = to_input(np.stack([event_window(band_features(clip, allev.FEATURES), .3, post_ms=allev.POST_MS)
                                for clip in test_data['audio']]))
    chord_data, random_data = np.load(allev.CHORD_TEST), np.load(allev.RANDOM_TEST)
    chord_x, random_x = to_input(chord_data['windows']), to_input(random_data['windows'])
    comparisons = {'validation': compare('validation', val_float, val_quant, val_labels, float_threshold,
                                         quant_threshold)}
    for name, x, labels in (('heldout_test', test_x, test_data['labels']),
                            ('chord_test', chord_x, chord_data['labels']),
                            ('random_test', random_x, random_data['labels'])):
        comparisons[name] = compare(name, model(x, training=False).numpy(), int8_logits(int8_path, x)[0], labels,
                                    float_threshold, quant_threshold)

    # Reference vectors: two of each chord-test kind plus held-out singles, dyads and no-pick windows.
    picks, sources = [], []
    for name, x, kinds in (('chord_test', chord_x, chord_data['kinds']), ('heldout_test', test_x, test_data['kinds'])):
        for kind in sorted(set(kinds)):
            for index in np.flatnonzero(kinds == kind)[:2]:
                picks.append(x[index])
                sources.append({'set': name, 'kind': str(kind), 'index': int(index)})
    np.save(args.out / 'x_test.npy', np.stack(picks))
    config = {'guitar_pitch_cnn': {
        'tflite_model': int8_path.name, 'float_model': None, 'model_name': 'GUITAR_PITCH_CNN',
        'train_data': None, 'test_data': 'x_test.npy', 'test_labels': None, 'test_labels_format': None,
        'classification_labels': None, 'test_vectors': list(range(len(picks))),
        'header_file_test_vector_cnt': len(picks), 'interlayer_buffer_size': 120000, 'psum_buffer_size': 180000,
        'get_quantized_data': False, 'run_all_variants': False, 'conv2d_setting': 'local_psum',
        'psum_buffer_placement': 'interlayer_buffer', 'normalize_scaleshift': True,
        'disable_op_quantization': True, 'op_radix': 0, 'log_level': 'info'}}
    (args.out / 'axon_compile.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (args.out / 'postprocess.json').write_text(json.dumps({
        'source_model': str(args.run / f'float_seed{args.seed}.keras'), 'seed': args.seed,
        'outputs': list(allev.NOTE_NAMES), 'input_shape': [1, 24, 96, 1], 'parameters': int(model.count_params()),
        'features': allev.FEATURES, 'post_ms': allev.POST_MS, 'context_ms': round(events.CONTEXT_S * 1000),
        'input_normalization': 'per window: floor at max-80 dB, subtract mean, divide by 20',
        'float_threshold': float_threshold, 'int8_validation_threshold': quant_threshold,
        'int8_logit_threshold': float(np.log(quant_threshold / (1 - quant_threshold))),
        'input_quantization': [float(v) for v in inp['quantization']],
        'output_quantization': [float(v) for v in out['quantization']],
        'calibration': {'events': args.calibration_events, 'pool': 'training notes only', 'seed': SPLIT_SEED + 900},
        'test_vectors': sources, 'comparisons': comparisons}, indent=2))
    print('int8 input', inp['quantization'], 'output', out['quantization'])
    print('thresholds float', float_threshold, 'int8', quant_threshold, '| vectors', dict(Counter(s['kind'] for s in sources)))
    print('Saved', args.out.resolve())


if __name__ == '__main__':
    main()
