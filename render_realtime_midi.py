#!/usr/bin/env python3
"""Prototype 3-pass real-time multi-channel MIDI:
  Ch 1 (idx 0): Unified 3-pass merged (36 ms DSP -> 72 ms Axon 64 ms -> 202 ms Axon 192 ms)
  Ch 2 (idx 1): Pass 0 only — CPU YIN mono tracker (~36 ms latency, true octave)
  Ch 3 (idx 2): Pass 1 only — Axon 64 ms fast poly (~72 ms latency, strict threshold)
  Ch 4 (idx 3): Pass 2 only — Axon 192 ms full harmony (~202 ms latency)

Includes attack-energy velocity, RMS-tracked Note Off (damping), and 20 ms CC 11 (Expression).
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
from scipy.signal import resample_poly

import render_riff_midi as rrm
from evaluate_onset_models import candidates, gated
from simulate_device_onsets import frame_scores, load_frontend
from stream_onset_experiments import RATE

SOUNDFONT = Path('/usr/share/sounds/sf2/FluidR3_GM.sf2')
ONSET_MODEL = Path('artifacts/onset_new3_scrape_hammer_models_20261124/float_seed44.keras')
FAST_MODEL = Path('artifacts/overnight_20261126/fast64_lesspool_muted15_a1/float_seed42.keras')
FULL_MODEL = Path('artifacts/overnight_20261126/lph64_m15_f3_3_a1/float_seed44.keras')

ONSET_THR = 0.95
FAST_THR = 0.90
FULL_THR = 0.65
CONFIRM_THR = 0.35
HSUM_GATE = 2.2

# Realistic hardware latencies from attack t0 (audio window + ~8-10 ms ADC/DMA/Axon/MIDI)
PASS0_WINDOW_S = 0.040  # 8 ms transient skip + 32 ms FFT window after energy crosses floor
PASS1_DELAY_S = 0.072
PASS2_DELAY_S = 0.202

BASE_MIDI = 48       # C3-B3 for polyphonic pitch-class channels
BASS_BASE_MIDI = 36  # C2-B2 for Ch 2 bassline regardless of played octave


def find_active(audio, onset_s, sr=RATE, max_wait_s=0.045, floor_db=-36.0):
    """Wait up to max_wait_s after onset_s for audio to cross floor_db (skips pre-strum silence)."""
    hop = int(round(0.004 * sr))
    i0 = int(round(onset_s * sr))
    for k in range(int(max_wait_s / 0.004)):
        pos = i0 + k * hop
        if pos + hop > len(audio):
            break
        db = 20 * np.log10(float(np.sqrt(np.mean(audio[pos:pos + hop] ** 2)) + 1e-12))
        if db >= floor_db:
            return pos / sr
    return onset_s


def hsum_pitch(audio, onset_s, sr=RATE, skip_s=0.008, win_s=0.032, midi_lo=40, midi_hi=76, harmonics=5):
    """Energy-anchored pre-onset-diff Harmonic Sum; returns (midi_int, ratio, ready_s) or (None, 0, onset_s)."""
    t_act = find_active(audio, onset_s, sr)
    i0 = int(round((t_act + skip_s) * sr))
    n = int(round(win_s * sr))
    ready_s = t_act + skip_s + win_s + 0.004  # +4 ms DSP/MIDI overhead
    if i0 < 0 or i0 + n > len(audio):
        return None, 0.0, ready_s
    nfft = 4096
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft(audio[i0:i0 + n] * w, n=nfft))
    ipre = max(0, int(round((t_act - win_s - 0.01) * sr)))
    if ipre + n <= len(audio):
        sp_pre = np.abs(np.fft.rfft(audio[ipre:ipre + n] * w, n=nfft))
        sp = np.maximum(sp - 0.9 * sp_pre, 0.0)
    df = sr / nfft
    scores = []
    for m in range(midi_lo, midi_hi + 1):
        f0 = 440.0 * 2 ** ((m - 69) / 12.0)
        s = 0.0
        for h in range(1, harmonics + 1):
            fh = f0 * h
            if fh >= sr / 2 - 20:
                break
            lo = int(np.floor(fh * 2 ** (-25 / 1200) / df))
            hi = int(np.ceil(fh * 2 ** (25 / 1200) / df))
            s += float(np.max(sp[max(1, lo):min(len(sp), hi + 1)])) * (0.85 ** (h - 1))
        scores.append((m, s))
    scores.sort(key=lambda x: -x[1])
    best_m, best_s = scores[0]
    others = [s for m, s in scores if (m - best_m) % 12 not in (0, 7)]
    ratio = best_s / (float(np.median(others)) + 1e-12)
    if ratio < HSUM_GATE:
        return None, ratio, ready_s
    return best_m, ratio, ready_s


def attack_velocity(audio, onset_s, sr=RATE):
    """Map 30 ms post-onset RMS (-45..-8 dBFS) to MIDI velocity 40..120."""
    i0 = int(round(onset_s * sr))
    seg = audio[i0:min(len(audio), i0 + int(round(0.030 * sr)))]
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(seg ** 2)) + 1e-12))
    return int(np.clip(round(40 + (rms_db + 45.0) / 37.0 * 80.0), 40, 120))


def sustain_end(audio, onset_s, next_onset_s, duration, sr=RATE, max_len_s=1.8, drop_db=24.0):
    """Estimate natural Note Off time when guitar RMS drops drop_db below onset peak or hits next onset."""
    limit = min(duration, onset_s + max_len_s, next_onset_s if next_onset_s is not None else duration)
    hop = int(round(0.010 * sr))
    i0 = int(round(onset_s * sr))
    i_end = int(round(limit * sr))
    if i_end <= i0 + hop:
        return min(duration, onset_s + 0.15)
    peak_rms = float(np.sqrt(np.mean(audio[i0:min(i_end, i0 + int(0.06 * sr))] ** 2)) + 1e-12)
    floor_rms = max(peak_rms * 10 ** (-drop_db / 20.0), 10 ** (-58.0 / 20.0))
    # Require 3 consecutive 10 ms hops below floor after initial 80 ms hold
    below = 0
    for pos in range(i0 + int(0.08 * sr), i_end - hop, hop):
        rms = float(np.sqrt(np.mean(audio[pos:pos + hop] ** 2)) + 1e-12)
        if rms < floor_rms:
            below += 1
            if below >= 3:
                return pos / sr
        else:
            below = 0
    return limit


def expression_cc(audio, duration, sr=RATE, step_s=0.020):
    """20 ms smoothed RMS envelope mapped to CC 11 (Expression) values 20..127."""
    hop = int(round(step_s * sr))
    out = []
    prev_val = -1
    smooth = 0.0
    for i in range(0, len(audio) - hop, hop):
        rms = float(np.sqrt(np.mean(audio[i:i + hop] ** 2)) + 1e-12)
        smooth = 0.6 * rms + 0.4 * smooth
        db = 20 * np.log10(smooth + 1e-12)
        val = int(np.clip(round(20 + (db + 55.0) / 45.0 * 107.0), 20, 127))
        if abs(val - prev_val) >= 2:
            out.append(pretty_midi.ControlChange(number=11, value=val, time=i / sr))
            prev_val = val
    return out


def render_wav(mid_path, audio, out_stem):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / 'r.wav'
        subprocess.run(['fluidsynth', '-ni', '-g', '0.6', '-F', str(wav), '-r', str(RATE),
                        str(SOUNDFONT), str(mid_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        synth = sf.read(wav, dtype='float32', always_2d=True)[0].mean(1)
    n = len(audio)
    synth = np.pad(synth[:n], (0, max(0, n - len(synth))))
    stereo = np.stack([audio * (0.7 / max(float(np.abs(audio).max()), 1e-9)),
                       synth * (0.7 / max(float(np.abs(synth).max()), 1e-9))], axis=1)
    sf.write(f'{out_stem}_guitarL_midiR.wav', stereo, RATE, subtype='PCM_24')


def write_single_channel_mid(notes, ccs, program, path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program)
    inst.notes.extend(notes)
    inst.control_changes.extend(ccs)
    midi.instruments.append(inst)
    midi.write(str(path))


def process_take(path, lib, onset_model, fast_model, full_model, out_dir):
    stereo, rate = sf.read(path, always_2d=True, dtype='float32')
    mono = stereo.mean(axis=1)
    pcm = np.clip(np.rint(resample_poly(mono, RATE, rate) * 32768), -32768, 32767).astype(np.int16)
    audio = pcm.astype(np.float32) / 32768
    duration = len(audio) / RATE
    found = candidates(audio, *frame_scores(lib, pcm))
    emitted = gated(found, rrm.onset_probability(onset_model, audio, found), ONSET_THR)
    times = np.array([o for o, _ in emitted if o + 0.210 <= duration])

    p_fast = rrm.predict_probability(fast_model, audio, times, 'v1', 64) if len(times) else np.zeros((0, 12))
    p_full = rrm.predict_probability(full_model, audio, times, 'v1', 192) if len(times) else np.zeros((0, 12))

    ch1_notes, ch2_notes, ch3_notes, ch4_notes = [], [], [], []
    csv_rows = []
    stats = {'onsets': len(times), 'p0_fired': 0, 'p0_cutoffs': 0, 'ch2_from_p1': 0, 'ch2_from_p2': 0,
             'p1_notes': 0, 'p1_cutoffs': 0, 'p2_notes': 0, 'p2_added_notes': 0}

    for i, t0 in enumerate(times):
        t0 = float(t0)
        next_t = float(times[i + 1]) if i + 1 < len(times) else None
        vel = attack_velocity(audio, t0)
        t_end_base = sustain_end(audio, t0, next_t, duration)

        # Pass 0: energy-anchored pre-onset-diff Harmonic Sum (~40 ms after active attack)
        midi0, ratio0, ready0 = hsum_pitch(audio, t0)
        pc0 = midi0 % 12 if midi0 is not None else None
        t0_p0 = min(ready0, duration - 0.05)
        t0_p1 = min(t0 + PASS1_DELAY_S, duration - 0.05)
        t0_p2 = min(t0 + PASS2_DELAY_S, duration - 0.05)

        pcs1 = [int(k) for k in np.flatnonzero(p_fast[i] >= FAST_THR)]
        pcs2 = [int(k) for k in np.flatnonzero(p_full[i] >= FULL_THR)]
        confirmed = {int(k) for k in np.flatnonzero(p_full[i] >= CONFIRM_THR)}

        # Ch 2: Low-octave bassline (C2-B2); Pass 0 first, falling back to Pass 1 then Pass 2
        if pc0 is not None:
            stats['p0_fired'] += 1
            ch2_end = max(t0_p0 + 0.08, min(t_end_base, duration))
            if pcs2 and pc0 not in confirmed:
                ch2_end = max(t0_p0 + 0.05, t0_p2)
            ch2_notes.append(pretty_midi.Note(velocity=vel, pitch=BASS_BASE_MIDI + pc0, start=t0_p0, end=ch2_end))
        elif pcs1:
            stats['ch2_from_p1'] += 1
            best_pc = max(pcs1, key=lambda k: p_fast[i, k])
            ch2_notes.append(pretty_midi.Note(velocity=vel, pitch=BASS_BASE_MIDI + best_pc, start=t0_p1,
                                              end=max(t0_p1 + 0.08, min(t_end_base, duration))))
        elif pcs2:
            stats['ch2_from_p2'] += 1
            best_pc = max(pcs2, key=lambda k: p_full[i, k])
            ch2_notes.append(pretty_midi.Note(velocity=vel, pitch=BASS_BASE_MIDI + best_pc, start=t0_p2,
                                              end=max(t0_p2 + 0.12, min(t_end_base + 0.15, duration))))

        # Ch 3: Pass 1 fast poly (64 ms)
        for pc in pcs1:
            stats['p1_notes'] += 1
            ch3_notes.append(pretty_midi.Note(velocity=vel, pitch=BASE_MIDI + pc, start=t0_p1,
                                              end=max(t0_p1 + 0.08, min(t_end_base, duration))))

        # Ch 4: Pass 2 full harmony (192 ms)
        for pc in pcs2:
            stats['p2_notes'] += 1
            ch4_notes.append(pretty_midi.Note(velocity=vel, pitch=BASE_MIDI + pc, start=t0_p2,
                                              end=max(t0_p2 + 0.12, min(t_end_base + 0.15, duration))))

        # Ch 1: Unified 3-pass merged (representative octave C3-B3)
        emitted_pcs = set()
        if pc0 is not None:
            emitted_pcs.add(pc0)
            if pc0 in confirmed or not pcs2:
                end = max(t0_p0 + 0.10, min(t_end_base, duration))
            else:
                stats['p0_cutoffs'] += 1
                end = max(t0_p0 + 0.05, t0_p2)
            ch1_notes.append(pretty_midi.Note(velocity=vel, pitch=BASE_MIDI + pc0, start=t0_p0, end=end))

        for pc in pcs1:
            if pc in emitted_pcs:
                continue
            emitted_pcs.add(pc)
            if pc in confirmed:
                end = max(t0_p1 + 0.10, min(t_end_base, duration))
            else:
                stats['p1_cutoffs'] += 1
                end = max(t0_p1 + 0.05, t0_p2)
            ch1_notes.append(pretty_midi.Note(velocity=vel, pitch=BASE_MIDI + pc, start=t0_p1, end=end))

        for pc in pcs2:
            if pc in emitted_pcs:
                continue
            stats['p2_added_notes'] += 1
            emitted_pcs.add(pc)
            soft_vel = max(35, int(round(vel * 0.85)))
            ch1_notes.append(pretty_midi.Note(velocity=soft_vel, pitch=BASE_MIDI + pc, start=t0_p2,
                                              end=max(t0_p2 + 0.12, min(t_end_base + 0.15, duration))))

        csv_rows.append([round(t0, 3), vel,
                         f"{rrm.NAMES[pc0]}({round(1000*(t0_p0-t0))}ms)" if pc0 is not None else '-',
                         ' '.join(rrm.NAMES[k] for k in pcs1) or '-',
                         ' '.join(rrm.NAMES[k] for k in pcs2) or '-'])

    ccs = expression_cc(audio, duration)
    stem = path.stem

    # Write 4-track multi-channel MIDI (tracks map to channels 1..4 in DAWs/plugins)
    multi = pretty_midi.PrettyMIDI()
    specs = [
        ('Ch1_Unified_3Pass', 24, ch1_notes),
        ('Ch2_Bass_LowOctave', 33, ch2_notes),     # Electric bass (C2-B2, Pass 0 + P1/P2 fallback)
        ('Ch3_Fast_Axon_64ms', 24, ch3_notes),
        ('Ch4_Full_Axon_192ms', 48, ch4_notes),    # String ensemble / pad
    ]
    for name, prog, notes in specs:
        inst = pretty_midi.Instrument(program=prog, name=name)
        inst.notes.extend(notes)
        inst.control_changes.extend(ccs)
        multi.instruments.append(inst)
    multi.write(str(out_dir / f'{stem}_3pass_multichannel.mid'))

    # Write individual single-channel MIDIs + guitarL/midiR WAV previews for Ch1, Ch2, Ch4
    for tag, prog, notes in [
        ('ch1_unified', 24, ch1_notes),
        ('ch2_bass_low_oct', 33, ch2_notes),
        ('ch4_full_192ms', 24, ch4_notes),
    ]:
        mid_p = out_dir / f'{stem}_{tag}.mid'
        write_single_channel_mid(notes, ccs, prog, mid_p)
        render_wav(mid_p, audio, out_dir / f'{stem}_{tag}')

    with open(out_dir / f'{stem}_3pass_events.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['onset_s', 'velocity', 'pass0_hsum', 'pass1_axon_64ms', 'pass2_axon_192ms'])
        w.writerows(csv_rows)

    print(f"{stem:16s} dur={duration:5.1f}s | {stats}", flush=True)
    return {'duration_s': round(duration, 2), **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sdk', type=Path, default=Path('/home/heykon/ncs/v3.3.0'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    onset_model = tf.keras.models.load_model(ONSET_MODEL, compile=False)
    fast_model = tf.keras.models.load_model(FAST_MODEL, compile=False)
    full_model = tf.keras.models.load_model(FULL_MODEL, compile=False)
    report = {'onset_model': str(ONSET_MODEL), 'fast_model': str(FAST_MODEL), 'full_model': str(FULL_MODEL),
              'delays_ms': {'pass0_dsp': 36, 'pass1_axon64': 72, 'pass2_axon192': 202},
              'thresholds': {'onset': ONSET_THR, 'fast64': FAST_THR, 'full192': FULL_THR, 'confirm': CONFIRM_THR},
              'takes': {}}
    with tempfile.TemporaryDirectory(prefix='rt-frontend-') as tmp:
        lib = load_frontend(args.sdk, tmp)
        for p in args.inputs:
            report['takes'][p.stem] = process_take(p, lib, onset_model, fast_model, full_model, args.out)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
