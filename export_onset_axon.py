#!/usr/bin/env python3
"""Quantize onset_chordhammer12 float_seed43.keras to int8, verify float/int8 and streaming-frontend
parity, and write Axon compiler config + C frontend parity vectors."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import yaml

import evaluate_onset_models as eom
from event_midi_prototype import event_features, spectral_frames
from train_onset_detector_pilot import metrics, prepare_features


def streaming_event_features(levels_full, onset_s):
    """Build (25, 97, 3) onset features directly from a continuous streaming spectral_frames() buffer,
    matching how pitch_frontend.c stores per-frame log-bands and RMS energy without re-padding."""
    center = round(onset_s * 16000 / 64)  # frame ending at onset_s -> 1-based index, 0-based is center-1
    # In event_features(audio, onset, 96): frame i=0..48 ends at (onset - 0.1) + (i+1)*0.004.
    # For i=24, frame ends at onset_s -> 0-based index in spectral_frames(full_audio) is center - 1.
    start = center - 25
    stop = start + 49
    if start < 0 or stop > len(levels_full):
        return None
    levels = levels_full[start:stop]
    relative = np.arange(1, 50) * 64 / 16000 - 0.1
    baseline = levels[relative <= -0.012].mean(0)
    difference = np.clip(0.5 + (levels - baseline), 0.0, 1.0)
    marker = np.broadcast_to((relative >= 0)[:, None], levels.shape).astype(np.float32)
    features = np.stack([levels, difference, marker], axis=-1)
    features = np.concatenate([features, features[-1:]], axis=0)
    return features.reshape(25, 2, 97, 3).mean(1).astype(np.float32)


def int8_logits(tflite_path, x):
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(tflite_path), num_threads=1)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    in_scale, in_zero = inp['quantization']
    out_scale, out_zero = out['quantization']
    result = np.empty(len(x), np.float32)
    for i, sample in enumerate(x):
        q = np.clip(np.round(sample / in_scale + in_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp['index'], q[None])
        interpreter.invoke()
        result[i] = (interpreter.get_tensor(out['index'])[0, 0].astype(np.float32) - out_zero) * out_scale
    return result, inp, out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -80.0, 80.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path,
                        default=Path('artifacts/overnight_20261126/onset_chordhammer12_models/float_seed43.keras'))
    parser.add_argument('--data', type=Path,
                        default=Path('artifacts/overnight_20261126/onset_chordhammer12_data'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_axon_chordhammer12_s43_20261207'))
    parser.add_argument('--threshold', type=float, default=0.95)
    parser.add_argument('--calibration-events', type=int, default=1200)
    args = parser.parse_args()

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    model = tf.keras.models.load_model(args.model, compile=False)
    assert model.input_shape == (None, 25, 97, 3) and model.output_shape == (None, 1)

    x, y, metadata = prepare_features(args.data / 'windows.npz', args.data / 'examples.csv')
    split = np.array([row['split'] for row in metadata])
    train_x, train_y = x[split == 'train'], y[split == 'train']
    val_x, val_y = x[split == 'validation'], y[split == 'validation']

    rng = np.random.default_rng(20261207)
    pos_idx = np.flatnonzero(train_y > 0.5)
    neg_idx = np.flatnonzero(train_y <= 0.5)
    n_half = args.calibration_events // 2
    cal_idx = np.concatenate([
        rng.choice(pos_idx, min(n_half, len(pos_idx)), replace=False),
        rng.choice(neg_idx, min(n_half, len(neg_idx)), replace=False),
    ])
    cal_x = train_x[cal_idx]

    args.out.mkdir(parents=True, exist_ok=True)
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    @tf.function(input_signature=[tf.TensorSpec([1, 25, 97, 3], tf.float32, name='onset_window')])
    def infer(window):
        return model(window, training=False)

    concrete = convert_variables_to_constants_v2(infer.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([sample[None]] for sample in cal_x)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_path = args.out / 'onset_cnn_int8.tflite'
    int8_path.write_bytes(converter.convert())

    val_float = model.predict(val_x, batch_size=64, verbose=0).reshape(-1)
    val_quant, inp, out = int8_logits(int8_path, val_x)
    in_scale, in_zero = float(inp['quantization'][0]), int(inp['quantization'][1])
    out_scale, out_zero = float(out['quantization'][0]), int(out['quantization'][1])
    print(f'val float vs int8: max_abs={np.abs(val_float - val_quant).max():.4f} '
          f'mean_abs={np.abs(val_float - val_quant).mean():.4f} '
          f'agree@0.95={np.mean((sigmoid(val_float) >= 0.95) == (sigmoid(val_quant) >= 0.95)):.4f}', flush=True)
    print('val float@0.95:', metrics(val_y.astype(bool), sigmoid(val_float), 0.95))
    print('val int8 @0.95:', metrics(val_y.astype(bool), sigmoid(val_quant), 0.95))
    print(f'input quant: scale={in_scale} zero={in_zero} | output quant: scale={out_scale} zero={out_zero}')

    # Evaluate float vs int8 (offline event_features) vs int8 (streaming ring-buffer) on real takes!
    takes = eom.load_takes(Path('/home/heykon/ncs/v3.3.0'))
    for mode in ('float_offline', 'int8_offline', 'int8_streaming'):
        probs = {}
        for name, take in takes.items():
            audio = take['audio']
            times = sorted({item[0] for items in take['found'].values() for item in items
                            if 0.0 <= item[0] <= len(audio) / 16000 - 0.096})
            if mode == 'int8_streaming':
                full_levels = spectral_frames(audio)
                feats, valid_t = [], []
                for t in times:
                    f = streaming_event_features(full_levels, t)
                    if f is not None:
                        feats.append(f)
                        valid_t.append(t)
                times = valid_t
                feats = np.stack(feats) if feats else np.zeros((0, 25, 97, 3), np.float32)
            else:
                feats = np.stack([event_features(eom.rrm.audio_window(audio, t), 0.1, post_ms=96)
                                  for t in times]) if times else np.zeros((0, 25, 97, 3), np.float32)
            if len(feats) == 0:
                probs[name] = {}
                continue
            if mode == 'float_offline':
                logits = model.predict(feats, batch_size=256, verbose=0).reshape(-1)
            else:
                logits, _, _ = int8_logits(int8_path, feats)
            probs[name] = dict(zip(times, sigmoid(logits)))
        onsets = {name: [o for o, _ in eom.gated(take['found'], probs[name], args.threshold)]
                  for name, take in takes.items()}
        quiet_pm = 60 * len(onsets['quietnoise']) / (len(takes['quietnoise']['audio']) / 16000)
        scrape_s = len(takes['slidingnoise']['audio']) / 16000
        scrape_pm = 60 * len([o for o in onsets['slidingnoise'] if o >= 0.8 * scrape_s]) / (0.2 * scrape_s)
        nat_m = len(eom.pair(onsets['natural'], takes['natural']['events']))
        ref_r = eom.scorer.score(eom.scorer.read_labels(eom.LABELS['ref']), [(o, frozenset()) for o in onsets['ref']])
        ref1_r = eom.scorer.score(eom.scorer.read_labels(eom.LABELS['ref1']), [(o, frozenset()) for o in onsets['ref1']])
        print(f"{mode:15s} @0.95 | ref {ref_r['groups']['all']['onsets_found']}/{ref_r['groups']['all']['onsets_required']} "
              f"extra {ref_r['extra_detections']:2d} | ref1 {ref1_r['groups']['all']['onsets_found']}/{ref1_r['groups']['all']['onsets_required']} "
              f"extra {ref1_r['extra_detections']:2d} | nat {nat_m}/{len(takes['natural']['events'])} extra {len(onsets['natural'])-nat_m:2d} "
              f"| quiet {quiet_pm:4.1f}/m scrape {scrape_pm:4.1f}/m | riff {len(onsets['testriff6_1'])}", flush=True)

    # Save 8 test vectors (4 positives, 4 negatives from validation) for Axon compiler bit-exact self-test
    v_pos = np.flatnonzero(val_y > 0.5)[:4]
    v_neg = np.flatnonzero(val_y <= 0.5)[:4]
    picks = np.concatenate([val_x[v_pos], val_x[v_neg]], axis=0)
    np.save(args.out / 'x_test.npy', picks)

    config = {'guitar_onset_cnn': {
        'tflite_model': int8_path.name, 'float_model': None, 'model_name': 'GUITAR_ONSET_CNN',
        'train_data': None, 'test_data': 'x_test.npy', 'test_labels': None, 'test_labels_format': None,
        'classification_labels': None, 'test_vectors': list(range(len(picks))),
        'header_file_test_vector_cnt': len(picks), 'interlayer_buffer_size': 40960, 'psum_buffer_size': 40960,
        'get_quantized_data': False, 'run_all_variants': False, 'conv2d_setting': 'local_psum',
        'psum_buffer_placement': 'interlayer_buffer', 'normalize_scaleshift': True,
        'disable_op_quantization': True, 'op_radix': 0, 'log_level': 'info',
    }}
    (args.out / 'axon_compile.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    logit_thr = float(np.log(args.threshold / (1.0 - args.threshold)))
    (args.out / 'postprocess.json').write_text(json.dumps({
        'source_model': str(args.model),
        'input_shape': [1, 25, 97, 3],
        'parameters': int(model.count_params()),
        'threshold': args.threshold,
        'logit_threshold': logit_thr,
        'input_quantization': [in_scale, in_zero],
        'output_quantization': [out_scale, out_zero],
    }, indent=2))
    print('Saved', args.out.resolve(), flush=True)


if __name__ == '__main__':
    main()
