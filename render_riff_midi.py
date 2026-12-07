#!/usr/bin/env python3
"""Offline riff -> MIDI: firmware frontend + improved DSP proposals + onset-model gate + pitch model + FluidSynth.

Also renders the current device pipeline (flux8, first-wins merge 80 ms, no onset model) for A/B listening.
"""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import tensorflow as tf
from scipy.signal import butter, resample_poly, sosfilt

from event_midi_prototype import event_features
from onset_grouping_benchmark import pair
from prepare_onset_training_data import audio_window
from preview_negative_onsets import load_source
from simulate_device_onsets import HOP_S, frame_scores, load_frontend, proposals
from stream_onset_experiments import RATE, bright, causal_level, decaying_peak, load, merge, rise_candidates
from train_acd_events import band_features, event_window, predict_probability, to_input

ONSET_RUN = Path('artifacts/auto_label_new2_20261114/models_F_auto_plus_new2')
ONSET_SEED = 43
PITCH_RUN = Path('artifacts/all_events_common_harmony_milder_asymmetric_20261109')
PITCH_INT8 = Path('artifacts/pitch_axon_milder_seed42_20261110')
SOUNDFONT = Path('/usr/share/sounds/sf2/FluidR3_GM.sf2')
PROGRAM, VELOCITY, BASE_MIDI, NOTE_LENGTH_S = 24, 96, 48, .4
TICK_PITCH, TICK_VELOCITY, TICK_LENGTH_S = 84, 80, .025
NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
ROUTES = ('flux8', 'rise10_abs50', 'high10')


class Int8Pitch:
    """Device int8 pitch model via TFLite: quantized input, dequantized logits, device logit threshold."""

    def __init__(self, directory=PITCH_INT8):
        self.meta = json.loads((directory / 'postprocess.json').read_text())
        self.interpreter = tf.lite.Interpreter(model_path=str(directory / 'pitch_cnn_int8.tflite'))
        self.interpreter.allocate_tensors()
        self.input, self.output = self.interpreter.get_input_details()[0], self.interpreter.get_output_details()[0]

    def logits(self, x):
        scale, zero = self.input['quantization']
        out_scale, out_zero = self.output['quantization']
        result = np.empty((len(x), 12), np.float32)
        for index, sample in enumerate(x):
            quantized = np.clip(np.rint(sample / scale + zero), -128, 127).astype(np.int8)[None]
            self.interpreter.set_tensor(self.input['index'], quantized)
            self.interpreter.invoke()
            result[index] = (self.interpreter.get_tensor(self.output['index'])[0].astype(np.float32) - out_zero) * out_scale
        return result

    def predict(self, audio, onsets):
        padded = np.concatenate([np.zeros(round(.3 * RATE), np.float32), audio, np.zeros(round(.3 * RATE), np.float32)])
        bands = band_features(padded, self.meta['features'])
        windows = np.stack([event_window(bands, onset + .3, post_ms=self.meta['post_ms']) for onset in onsets])
        return self.logits(to_input(windows)) >= self.meta['int8_logit_threshold']


def pitch_check(float_model, float_threshold, int8):
    """Exact pitch-set accuracy of float vs int8 on the held-out pitch test clips (event at 0.3 s)."""
    test = np.load('captures/all_classes_test_heldout_20261103/test.npz')
    onsets = np.zeros(1) + .3
    labels, kinds = test['labels'], test['kinds']
    float_sets, int8_sets = [], []
    for audio in test['audio']:
        float_sets.append(predict_probability(float_model, audio, onsets, 'v1', 192)[0] >= float_threshold)
        int8_sets.append(int8.predict(audio, onsets)[0])
    float_sets, int8_sets = np.array(float_sets), np.array(int8_sets)
    scored = labels >= 0
    def exact(sets, mask):
        return round(float(np.mean([np.array_equal(s[m], (l > 0)[m]) for s, l, m in
                                    zip(sets[mask], labels[mask], scored[mask])])), 4)
    result = {}
    for kind in ['all', *sorted(set(kinds))]:
        mask = np.ones(len(kinds), bool) if kind == 'all' else kinds == kind
        result[kind] = {'float_exact': exact(float_sets, mask), 'int8_exact': exact(int8_sets, mask),
                        'float_int8_identical': round(float(np.mean(np.all(float_sets[mask] == int8_sets[mask], 1))), 4)}
    return result


def routes(audio, flux, audible):
    level = causal_level(audio)
    high = sosfilt(butter(4, 3000, 'highpass', fs=RATE, output='sos'), audio)
    high_level = causal_level(high)
    return {'flux8': [(onset * HOP_S, frame * HOP_S, score) for onset, frame, score in proposals(flux, audible, 8.)],
            'rise10_abs50': rise_candidates(level, decaying_peak(level, 10), 10, (10, 30), abs_floor=-50.),
            'high10': bright(audio, high, rise_candidates(high_level, decaying_peak(high_level, 10), 10, (10, 30),
                                                          min_rise=9., floor_db=-13., abs_floor=-75.), -22.)}


def onset_probability(model, audio, found):
    times = sorted({item[0] for items in found.values() for item in items if .0 <= item[0] <= len(audio) / RATE - .096})
    if not times:
        return {}
    features = np.stack([event_features(audio_window(audio, time), .1, post_ms=96) for time in times])
    logits = model.predict(features, batch_size=256, verbose=0).reshape(-1)
    return dict(zip(times, 1 / (1 + np.exp(-np.clip(logits, -80, 80)))))


def gated(found, probability, threshold):
    return merge([[(onset, max(decision, onset + .096), *rest) for onset, decision, *rest in found[route]
                   if probability.get(onset, 0.) >= threshold] for route in ROUTES], .08, refine=(1,))


def choose_threshold(model):
    """Threshold maximizing F1 on held-out natural playing (excluded from the onset model's training)."""
    natural = next(source for source in load(Path('artifacts/dsp_stream_experiments_20261113/sources.pkl'), None)
                   if source['name'] == 'onset2/natural.wav')
    found = routes(natural['audio'], natural['flux'], natural['audible'])
    probability = onset_probability(model, natural['audio'], found)
    sweep = []
    for threshold in np.round(np.arange(.05, .96, .05), 2):
        emitted = gated(found, probability, threshold)
        matched = len(pair([onset for onset, _ in emitted], natural['events']))
        extra = len(emitted) - matched
        precision, recall = matched / max(len(emitted), 1), matched / len(natural['events'])
        sweep.append({'threshold': float(threshold), 'matched': matched, 'events': len(natural['events']),
                      'extra': extra, 'f1': round(2 * precision * recall / max(precision + recall, 1e-9), 4)})
    best = max(sweep, key=lambda row: (row['f1'], row['threshold']))
    return best, sweep


def render(path_stem, notes, duration, guitar):
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=PROGRAM)
    for onset, classes in notes:
        if not classes:
            # Onset with no confident pitch: audible tick instead of silence.
            instrument.notes.append(pretty_midi.Note(velocity=TICK_VELOCITY, pitch=TICK_PITCH, start=onset,
                                                      end=min(onset + TICK_LENGTH_S, duration)))
        for pitch_class in classes:
            instrument.notes.append(pretty_midi.Note(velocity=VELOCITY, pitch=BASE_MIDI + pitch_class,
                                                      start=onset, end=min(onset + NOTE_LENGTH_S, duration)))
    midi.instruments.append(instrument)
    midi.write(f'{path_stem}.mid')
    with tempfile.TemporaryDirectory() as temporary:
        rendered_path = Path(temporary) / 'render.wav'
        subprocess.run(['fluidsynth', '-ni', '-g', '0.5', '-F', str(rendered_path), '-r', str(RATE), str(SOUNDFONT),
                        f'{path_stem}.mid'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        synth = sf.read(rendered_path, dtype='float32', always_2d=True)[0].mean(1)
    samples = len(guitar)
    synth = np.pad(synth[:samples], (0, max(0, samples - len(synth))))
    stereo = np.stack([guitar * (.7 / max(float(np.abs(guitar).max()), 1e-9)),
                       synth * (.7 / max(float(np.abs(synth).max()), 1e-9))], axis=1)
    sf.write(f'{path_stem}_guitarL_midiR.wav', stereo, RATE, subtype='PCM_24')
    sf.write(f'{path_stem}_midi_only.wav', stereo[:, 1], RATE, subtype='PCM_24')


def dedup(notes, window_s):
    """Drop pitch classes played within window_s; onsets left with only duplicates are dropped (no tick)."""
    last_played, result, dropped = {}, [], 0
    for onset, classes in notes:
        fresh = [pitch for pitch in classes if onset - last_played.get(pitch, -1e9) > window_s]
        dropped += len(classes) - len(fresh)
        if classes and not fresh:
            continue
        for pitch in fresh:
            last_played[pitch] = onset
        result.append((onset, fresh))
    return result, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='Audio paths or archive.zip!member source ids')
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/riff_midi_20261116'))
    parser.add_argument('--int8', action='store_true', help='Use the device int8 pitch model (improved pipeline only)')
    parser.add_argument('--dedup-ms', type=float, default=0.,
                        help='Also render a version where a pitch class played within this window is not re-triggered')
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError(f'Refusing to overwrite {args.out}')
    onset_model = tf.keras.models.load_model(ONSET_RUN / f'float_seed{ONSET_SEED}.keras', compile=False)
    best, sweep = choose_threshold(onset_model)
    print('onset threshold chosen on held-out natural:', best, flush=True)
    pitch_scores = json.loads((PITCH_RUN / 'scores.json').read_text())
    pitch_model = tf.keras.models.load_model(PITCH_RUN / 'float_seed42.keras', compile=False)
    pitch_threshold = pitch_scores['seeds']['42']['threshold']
    int8 = Int8Pitch() if args.int8 else None
    args.out.mkdir(parents=True)
    report = {'onset_model': f'{ONSET_RUN}/float_seed{ONSET_SEED}.keras', 'onset_threshold': best,
              'threshold_sweep_natural': sweep, 'pitch_model': f'{PITCH_RUN}/float_seed42.keras',
              'pitch_threshold': pitch_threshold, 'riffs': {}}
    if int8:
        report['pitch_model'] = f'{PITCH_INT8}/pitch_cnn_int8.tflite'
        report['pitch_threshold'] = {'int8_logit': int8.meta['int8_logit_threshold']}
        report['pitch_check_heldout'] = pitch_check(pitch_model, pitch_threshold, int8)
        print('held-out pitch check:', json.dumps(report['pitch_check_heldout']), flush=True)
    with tempfile.TemporaryDirectory(prefix='riff-frontend-') as temporary:
        library = load_frontend(args.sdk, temporary)
        for source in args.inputs:
            if '!' in source:
                mono, rate, _ = load_source(source)
                stem_name = Path(source.split('!', 1)[1]).stem
            else:
                stereo, rate = sf.read(source, always_2d=True, dtype='float32')
                mono, stem_name = stereo.mean(axis=1), Path(source).stem
            audio = resample_poly(mono, RATE, rate).astype(np.float32)
            pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
            audio = pcm.astype(np.float32) / 32768
            flux, audible = frame_scores(library, pcm)
            found = routes(audio, flux, audible)
            duration = len(audio) / RATE
            pipelines = {'improved': gated(found, onset_probability(onset_model, audio, found), best['threshold'])}
            if not int8:
                pipelines['device_now'] = merge([found['flux8']], .08)
            summary = {}
            for name, emitted in pipelines.items():
                onsets = np.array([onset for onset, _ in emitted if onset + .192 <= duration])
                if not len(onsets):
                    probability = np.zeros((0, 12), bool)
                elif int8:
                    probability = int8.predict(audio, onsets)
                else:
                    probability = predict_probability(pitch_model, audio, onsets, pitch_scores['features'],
                                                      pitch_scores['post_ms']) >= pitch_threshold
                notes = [(float(onset), [int(i) for i in np.flatnonzero(row)])
                         for onset, row in zip(onsets, probability)]
                if int8:
                    float_sets = predict_probability(pitch_model, audio, onsets, pitch_scores['features'],
                                                     pitch_scores['post_ms']) >= pitch_threshold
                    summary['float_int8_identical_sets'] = round(float(np.mean(np.all(float_sets == probability, 1))), 4)
                variants = {'': notes}
                if args.dedup_ms:
                    deduped, dropped = dedup(notes, args.dedup_ms / 1000)
                    variants[f'_dedup{args.dedup_ms:g}ms'] = deduped
                    summary[f'dedup{args.dedup_ms:g}ms_dropped_notes'] = dropped
                    summary[f'dedup{args.dedup_ms:g}ms_dropped_onsets'] = len(notes) - len(deduped)
                for suffix, variant in variants.items():
                    stem = args.out / f'{stem_name}_{name}{"_int8" if int8 else ""}{suffix}'
                    render(stem, variant, duration, audio)
                    with open(f'{stem}_events.csv', 'w', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(['onset_s', 'pitch_classes'])
                        writer.writerows([(round(onset, 3), ' '.join(NAMES[i] for i in classes) or '-')
                                          for onset, classes in variant])
                summary[name] = {'onsets': len(notes), 'silent_onsets': sum(not classes for _, classes in notes),
                                 'notes': sum(len(classes) for _, classes in notes)}
            report['riffs'][stem_name] = {'duration_s': round(duration, 2), **summary}
            print(stem_name, report['riffs'][stem_name], flush=True)
    report['limitations'] = ('Pitch classes only, fixed octave C3-B3, fixed 0.4 s notes, no velocity or note-off from '
                             'audio. Onsets with no pitch above threshold play a 25 ms C6 tick. Test riffs are ~7 dB '
                             'louder than the standard gain setting and peak at 0 dBFS. Onset threshold chosen on '
                             'natural.wav. Int8 path is TFLite on host, not the Axon simulator or board.')
    (args.out / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
