#!/usr/bin/env python3
"""Check the firmware frontend against Python and emit identical-PCM boot fixtures."""

import argparse
import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from train_acd_events import band_features, event_window, to_input


def build_library(sdk, output, post_ms=192):
    dsp = sdk / 'modules/lib/cmsis-dsp'
    transforms = ['arm_rfft_fast_f32', 'arm_rfft_fast_init_f32', 'arm_cfft_f32',
                  'arm_cfft_init_f32', 'arm_cfft_radix8_f32', 'arm_bitreversal2']
    sources = [dsp / f'Source/TransformFunctions/{name}.c' for name in transforms]
    sources += [dsp / f'Source/CommonTables/{name}.c'
                for name in ('arm_common_tables', 'arm_const_structs')]
    subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-D__GNUC_PYTHON__',
                    f'-DPITCH_POST_FRAMES={post_ms // 4}',
                    '-I', str(dsp / 'Include'), '-I', str(dsp / 'PrivateInclude'),
                    '-I', str(sdk / 'modules/hal/cmsis/CMSIS/Core/Include'),
                    'axon_audio/src/pitch_frontend.c', *map(str, sources), '-lm', '-o', str(output)],
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, required=True)
    parser.add_argument('--model', type=Path,
                        default=Path('artifacts/pitch_axon_milder_seed42_20261110'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/pitch_frontend_20261110'))
    args = parser.parse_args()
    metadata = json.loads((args.model / 'postprocess.json').read_text())
    post_ms = int(metadata.get('post_ms', 192))
    post_frames = post_ms // 4
    scale, zero = metadata['input_quantization']
    zero = int(zero)
    dataset = np.load('captures/all_classes_test_heldout_20261103/test.npz')
    duration = 8192
    time = np.arange(duration) / 16000
    rng = np.random.default_rng(42)
    audio_cases = {'silence': np.zeros(duration), 'noise': rng.normal(0, .01, duration),
                   'tones': .3 * np.sin(2 * np.pi * 110 * time) +
                            .1 * np.sin(2 * np.pi * 277.18 * time),
                   'recorded_dyad': dataset['audio'][np.flatnonzero(dataset['kinds'] == 'dyad')[0]]}
    fixtures, checks = [], []
    with tempfile.TemporaryDirectory(prefix='guitar-pitch-') as temporary:
        library_path = Path(temporary) / 'frontend.so'
        build_library(args.sdk, library_path, post_ms=post_ms)
        library = ctypes.CDLL(str(library_path))
        float_pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        int8_pointer = np.ctypeslib.ndpointer(dtype=np.int8, flags='C_CONTIGUOUS')
        library.pitch_frontend_push.argtypes = [ctypes.c_int16]
        library.pitch_frontend_push.restype = ctypes.c_bool
        library.pitch_frontend_window.argtypes = [ctypes.c_uint32, float_pointer]
        library.pitch_frontend_quantize.argtypes = [float_pointer, ctypes.c_float, ctypes.c_int,
                                                    int8_pointer]
        for name, audio in audio_cases.items():
            audio = np.pad(audio, (0, max(0, duration - len(audio))))[:duration]
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
            reference = band_features(pcm.astype(np.float32) / 32768, 'v1')
            assert library.pitch_frontend_init() == 0
            latest_expected = None
            levels = np.empty((24, 96), np.float32)
            assert library.pitch_frontend_window(24, levels) == -11
            for sample_index, sample in enumerate(pcm, 1):
                ready = library.pitch_frontend_push(int(sample))
                assert ready == (sample_index % 64 == 0)
                frame = sample_index // 64
                if ready and frame in (72, 80, 100, 128):
                    center = frame - post_frames
                    assert library.pitch_frontend_window(center, levels) == 0
                    expected = event_window(reference, center * .004, post_ms=post_ms)
                    actual = np.empty((24, 96), np.int8)
                    library.pitch_frontend_quantize(levels, scale, zero, actual)
                    latest_expected = np.clip(np.rint(to_input(expected[None])[0, :, :, 0] /
                                                       scale + zero), -128, 127).astype(np.int8)
                    delta = np.abs(actual.astype(int) - latest_expected.astype(int))
                    assert delta.max() <= 1, (name, frame, delta.max())
                    checks.append({'case': name, 'frame': frame, 'max_int8_difference': int(delta.max()),
                                   'changed_elements': int(np.count_nonzero(delta)),
                                   'mean_band_db_difference': float(np.abs(levels - expected).mean())})
            assert library.pitch_frontend_window(24, levels) == -61
            fixtures.append((name, pcm, latest_expected))
    args.out.mkdir(parents=True, exist_ok=True)
    lines = ['#ifndef PITCH_FRONTEND_VECTORS_H_', '#define PITCH_FRONTEND_VECTORS_H_',
             f'#define PITCH_INPUT_SCALE {scale:.12g}f', f'#define PITCH_INPUT_ZERO ({int(zero)})',
             f'#define PITCH_LOGIT_THRESHOLD {metadata["int8_logit_threshold"]:.12g}f',
             f'#define PITCH_TEST_CENTER_FRAME {128 - post_frames}', '#define PITCH_TEST_SAMPLE_COUNT 8192']
    for index, (_, pcm, expected) in enumerate(fixtures):
        for ctype, suffix, values in [('int16_t', 'pcm', pcm), ('int8_t', 'expected', expected.ravel())]:
            lines.append(f'static const {ctype} pitch_test_{suffix}_{index}[] = {{')
            lines.extend('\t' + ', '.join(map(str, values[start:start + 24])) + ','
                         for start in range(0, len(values), 24))
            lines.append('};')
    lines += ['static const int16_t *const pitch_test_pcm[] = {',
              ', '.join(f'pitch_test_pcm_{index}' for index in range(len(fixtures))), '};',
              'static const int8_t *const pitch_test_expected[] = {',
              ', '.join(f'pitch_test_expected_{index}' for index in range(len(fixtures))), '};', '#endif']
    (args.out / 'pitch_frontend_vectors.h').write_text('\n'.join(lines) + '\n')
    report = {'checks': checks, 'model': str(args.model),
              'model_sha256': hashlib.sha256((args.model / 'pitch_cnn_int8.tflite').read_bytes()).hexdigest(),
              'fixture_cases': [name for name, _, _ in fixtures]}
    (args.out / 'host_parity.json').write_text(json.dumps(report, indent=2))
    print(f'PASS: {len(checks)} windows; max int8 difference '
          f'{max(check["max_int8_difference"] for check in checks)}')
    print('Boot fixtures:', (args.out / 'pitch_frontend_vectors.h').resolve())


if __name__ == '__main__':
    main()