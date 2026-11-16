#!/usr/bin/env python3
"""Prepare normalized listening chunks and a blank event-label template."""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft


RECORDINGS = {
    'onset/APullOffAscend.wav': 'A-string frets 1-12: pick each fretted note, then pull off to open A.',
    'onset/AUpDownAscend.wav': 'A-major shape on the A string; eight down and eight up strums per fret, alternating direction.',
    'onset/ELowUpDownAscend.wav': 'E-major shape on low E; eight down and eight up strums per fret, alternating direction.',
    'onset/GPullOffCD.wav': 'One initial G-string D7 pick; repeated C5 pull-off, D7 hammer-on, C5 pull-off transitions.',
    'onset/Slide5-7.wav': 'Six individual one-way slides, one per string, fret 5 to fret 7.',
}
IGNORED = ('onset/untitled.mp3',)
TARGET_PEAK = .8
SILENCE_DB, SILENCE_MIN_S, SILENCE_BRIDGE_S = -55., .6, .1
ANNOTATION_FIELDS = (
    'source_file', 'source_sha256', 'event_id', 'start_s', 'target_s', 'event_type', 'attack_type',
    'pitches_midi', 'pitches_before_midi', 'strings', 'frets', 'direction', 'group_id', 'status',
    'reviewer_notes',
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def take_boundaries(audio, rate):
    hop = round(rate * .01)
    frames = audio[:len(audio) // hop * hop].reshape(-1, hop, audio.shape[1])
    rms = np.sqrt(np.mean(frames**2, axis=(1, 2)))
    quiet = 20 * np.log10(rms + 1e-12) < SILENCE_DB
    edges = np.diff(np.r_[False, quiet, False].astype(int))
    intervals = []
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if intervals and (start - intervals[-1][1]) * hop / rate <= SILENCE_BRIDGE_S:
            intervals[-1][1] = int(stop)
        else:
            intervals.append([int(start), int(stop)])
    gaps = [(start * hop / rate, stop * hop / rate) for start, stop in intervals
            if (stop - start) * hop / rate >= SILENCE_MIN_S
            and start > 0 and stop < len(quiet)]
    return [0.] + [(start + stop) / 2 for start, stop in gaps] + [len(audio) / rate], gaps


def onset_candidates(audio, rate, separation_s=.12, prominence_share=.12):
    mono = resample_poly(audio.mean(axis=1), 16000, rate).astype(np.float32)
    _, times, spectrum = stft(mono, 16000, nperseg=256, noverlap=192)
    compressed = np.log1p(np.abs(spectrum) * 1000)
    flux = np.maximum(np.diff(compressed, axis=1, prepend=compressed[:, :1]), 0).mean(axis=0)
    peaks, properties = find_peaks(flux, distance=round(separation_s / .004),
                                  prominence=max(float(flux.max()) * prominence_share, .002))
    candidates = []
    for peak, prominence in zip(peaks, properties['prominences']):
        first = max(0, peak - 8)
        floor = float(flux[first:peak + 1].min())
        crossing = peak
        while crossing > first and flux[crossing - 1] > floor + .2 * (flux[peak] - floor):
            crossing -= 1
        candidate_time = max(0., float(times[crossing]) - .004)
        center = round(candidate_time * 16000)
        before = mono[max(0, center - 320):center]
        after = mono[center:min(len(mono), center + 480)]
        before_rms = float(np.sqrt(np.mean(before**2))) if len(before) else 0.
        after_rms = float(np.sqrt(np.mean(after**2))) if len(after) else 0.
        if after_rms >= max(before_rms * .5, 1e-5):
            candidates.append((candidate_time, float(prominence)))
    return candidates


def valley_rise_candidates(audio, rate, min_rise_db=6., slope_db=6., floor_db=-30., window_s=.01,
                           hop_s=.002, valley_s=.03, sustain_s=(.02, .05), group_s=.08, slow_rise_db=9.):
    """Attacks as steep envelope rises out of a local dip that stay up; releases fall and contact clicks fall back."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    hop = round(hop_s * rate)
    power = uniform_filter1d(mono.astype(np.float64)**2, round(window_s * rate))[::hop]
    level = 10 * np.log10(np.maximum(power, 1e-14))
    span, back = round(window_s / hop_s), round(valley_s / hop_s)
    first, last = (round(value / hop_s) for value in sustain_s)
    slope = np.r_[level[span:] - level[:-span], np.zeros(span)]
    steep, _ = find_peaks(slope, height=slope_db / 2, distance=span)
    loudest = level.max()
    found = []
    for index in steep:
        valley = max(0, index - back) + int(np.argmin(level[max(0, index - back):index + 1]))
        top = float(level[index:index + back + 1].max())
        held = level[index + span + first:index + span + last]
        rise = top - level[valley]
        # Strums over ringing strings rise more gradually; accept them only with a larger total rise.
        if (top < loudest + floor_db or rise < (min_rise_db if slope[index] >= slope_db else slow_rise_db)
                or not len(held) or np.median(held) - level[valley] < min_rise_db):
            continue
        onset = valley + int(np.argmax(level[valley:] >= level[valley] + .2 * rise))
        if found and (onset - found[-1][0]) * hop_s < group_s:
            if rise > found[-1][1]:
                found[-1] = (onset, rise)
            continue
        found.append((onset, rise))
    return [(onset * hop / rate, float(rise)) for onset, rise in found]


def envelope_periodicity(mono, rate, time, history_s=.5, lags_s=(.04, .3)):
    """Peak autocorrelation of the detrended level envelope before a candidate; beating modulates periodically."""
    hop = round(.002 * rate)
    first = max(0, round((time - history_s) * rate))
    section = mono[first:round((time + .1) * rate)].astype(np.float64)
    level = 10 * np.log10(np.maximum(uniform_filter1d(section**2, round(.01 * rate))[::hop], 1e-14))
    if len(level) < 120:
        return 0.
    detrended = (level - np.convolve(level, np.ones(51) / 51, 'same'))[25:-25]
    correlation = np.correlate(detrended, detrended, 'full')[len(detrended) - 1:]
    correlation /= max(correlation[0], 1e-12)
    return float(correlation[round(lags_s[0] * rate / hop):round(lags_s[1] * rate / hop) + 1].max())


def beating_ripple(mono, rate, time, rise, max_rise_db=10., max_breadth=.1, periodic_breadth=.15,
                   min_periodicity=.7, max_return_db=1., gap_s=.015, band_hz=(80, 8000), active_db=50.):
    """Small dip-and-recovery of a ringing sound: few partials rise and the level only returns to before the dip."""
    if rise >= max_rise_db:
        return False
    size = 2 ** round(np.log2(.02 * rate))
    frequency = np.fft.rfftfreq(size, 1 / rate)
    band = (frequency >= band_hz[0]) & (frequency <= band_hz[1])
    def spectrum(center):
        first = round(center * rate) - size // 2
        segment = np.pad(mono[max(0, first):max(0, first + size)], (max(0, -first), 0))
        segment = np.pad(segment, (0, size - len(segment)))[:size]
        return 20 * np.log10(np.abs(np.fft.rfft(segment * np.hanning(size)))[band] + 1e-12)
    before, after = spectrum(time - gap_s), spectrum(time + gap_s)
    reference = np.maximum(before, after)
    change = (after - before)[reference >= reference.max() - active_db]
    breadth = np.mean(change > 3)
    if breadth >= periodic_breadth or (breadth >= max_breadth
                                       and envelope_periodicity(mono, rate, time) < min_periodicity):
        return False
    def median_db(first_s, last_s):
        section = mono[max(0, round(first_s * rate)):max(1, round(last_s * rate))].astype(np.float64)
        power = uniform_filter1d(section**2, round(.01 * rate)) if len(section) else np.zeros(1)
        return float(np.median(10 * np.log10(np.maximum(power, 1e-14))))
    return median_db(time + .03, time + .06) - median_db(time - .08, time - .03) < max_return_db


def multiband_candidates(audio, rate, min_rise_db=6., high_hz=3000., high_rise_db=9., group_s=.08,
                         high_floor_db=-13., brightness_db=-22., reject_beating=True):
    """Broadband suggestions plus bright high-band rises, which reveal re-strums that choke a louder ringing chord."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    broad = [candidate for candidate in valley_rise_candidates(audio, rate, min_rise_db=min_rise_db)
             if not (reject_beating and beating_ripple(mono, rate, *candidate))]
    highpassed = sosfiltfilt(butter(4, high_hz, 'highpass', fs=rate, output='sos'), mono)
    high = valley_rise_candidates(highpassed, rate, min_rise_db=high_rise_db, slow_rise_db=max(9., high_rise_db),
                                  floor_db=high_floor_db)
    window = round(.01 * rate)
    def after_db(signal, time):
        first = round(time * rate) + 2 * window
        return 10 * np.log10(max(float(np.mean(signal[first:first + 3 * window]**2)), 1e-14))
    # Single picks also have high-band clicks, but strums stay bright relative to the full signal.
    extra = [candidate for candidate in high
             if all(abs(candidate[0] - time) >= group_s for time, _ in broad)
             and after_db(highpassed, candidate[0]) - after_db(mono, candidate[0]) >= brightness_db]
    return sorted(broad + extra)


def legato_candidates(audio, rate, picks, novelty_db=4., level_floor_db=-23., max_decay_db=6., window=4096, hop_s=.004,
                      lag_s=.02, band_hz=(70, 2000), spectral_floor_db=40., pick_guard_s=.08):
    """Pitch changes without a new attack: harmonic content changes while the overall level need not rise."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    hop = round(hop_s * rate)
    frequency, times, spectrum = stft(mono, rate, nperseg=window, noverlap=window - hop, boundary=None, padded=False)
    band = (frequency >= band_hz[0]) & (frequency <= band_hz[1])
    shape = 20 * np.log10(np.abs(spectrum[band]) + 1e-9)
    # Normalising each frame to its own peak makes this respond to pitch content, not loudness.
    shape = np.maximum(shape - shape.max(axis=0, keepdims=True), -spectral_floor_db)
    lag = round(lag_s / hop_s)
    novelty = np.zeros(shape.shape[1])
    novelty[lag:-lag] = np.maximum(shape[:, 2 * lag:] - shape[:, :-2 * lag], 0).mean(axis=0)
    level = 10 * np.log10(np.maximum(uniform_filter1d(mono.astype(np.float64)**2, round(.01 * rate)), 1e-14))
    peaks, _ = find_peaks(novelty, height=novelty_db, distance=round(pick_guard_s / hop_s))
    pick_times = np.array(picks)
    step = round(.02 * rate)
    def kept(sample):
        before = np.median(level[max(0, sample - 3 * step):sample]) if sample else level[0]
        after = np.median(level[sample + step // 2:sample + 3 * step]) if sample + step // 2 < len(level) else level[-1]
        # Spectral changes while the note fades are decay artefacts, not new notes.
        return level[sample] >= level.max() + level_floor_db and after - before >= -max_decay_db
    return [(float(times[peak]), float(novelty[peak])) for peak in peaks
            if kept(min(len(mono) - 1, round(times[peak] * rate)))
            and (not len(pick_times) or np.min(np.abs(pick_times - times[peak])) >= pick_guard_s)]


def refine_onset_times(mono, rate, times, window=1024, search_s=(-.03, .05), hop_s=.002, band_hz=(70, 6000)):
    """Snap each onset to where short-window spectral flux first reaches half its local attack peak."""
    frequency, frames, spectrum = stft(mono, rate, nperseg=window, noverlap=window - round(hop_s * rate),
                                       boundary=None, padded=False)
    band = (frequency >= band_hz[0]) & (frequency <= band_hz[1])
    magnitude = np.log1p(np.abs(spectrum[band]) * 1000)
    flux = np.r_[0., np.maximum(np.diff(magnitude, axis=1), 0).mean(axis=0)]
    refined = []
    for time in times:
        nearby = np.flatnonzero((frames >= time + search_s[0]) & (frames <= time + search_s[1]))
        if not len(nearby):
            refined.append(time)
            continue
        peak = start = nearby[np.argmax(flux[nearby])]
        while start > nearby[0] and flux[start - 1] >= .5 * flux[peak]:
            start -= 1
        refined.append(float(frames[start]))
    return refined


def combined_onset_candidates(audio, rate, min_rise_db=6., max_mute_drop_db=12., refine=True):
    """One onset list from energy-rise (picks, strums) and harmonic-change (legato, masked strums) evidence."""
    picks = multiband_candidates(audio, rate, min_rise_db=min_rise_db)
    found = picks + legato_candidates(audio, rate, [time for time, _ in picks])
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    level = 10 * np.log10(np.maximum(uniform_filter1d(mono.astype(np.float64)**2, round(.01 * rate)), 1e-14))
    def median_db(first_s, last_s):
        section = level[max(0, round(first_s * rate)):max(1, round(last_s * rate))]
        return float(np.median(section)) if len(section) else float(level[-1])
    # Mutes and releases can create a transient, but the sound then collapses instead of continuing.
    kept = sorted((time, strength) for time, strength in found
                  if median_db(time + .05, time + .15) - median_db(time - .1, time) >= -max_mute_drop_db)
    if not refine or not kept:
        return kept
    # Energy-rise times match approved pick labels; only harmonic and high-band evidence needs re-timing.
    attacks = {time for time, _ in valley_rise_candidates(audio, rate, min_rise_db=min_rise_db)}
    times = refine_onset_times(mono, rate, [time for time, _ in kept])
    return sorted((time if time in attacks else refined, strength)
                  for (time, strength), refined in zip(kept, times))


def strum_candidates(audio, rate):
    candidates = onset_candidates(audio, rate, separation_s=.16, prominence_share=.06)
    sequences = []
    for period in np.arange(.20, .365, .004):
        states = {(1, index): (np.log(max(strength, 1e-9)), [index])
                  for index, (_, strength) in enumerate(candidates)}
        for length in range(2, 17):
            for index, (time, strength) in enumerate(candidates):
                choices = []
                for previous in range(index):
                    interval = time - candidates[previous][0]
                    if (length - 1, previous) not in states or not .65 * period <= interval <= 1.45 * period:
                        continue
                    score, path = states[length - 1, previous]
                    score += np.log(max(strength, 1e-9)) - 4 * ((interval - period) / period)**2
                    choices.append((score, path + [index]))
                if choices:
                    states[length, index] = max(choices, key=lambda item: item[0])
        sequences.extend((score, [candidates[index] for index in path])
                         for (length, _), (score, path) in states.items() if length == 16)
    if not sequences:
        return candidates, 'No coherent 16-attack sequence found; manual review required.'
    return max(sequences, key=lambda item: item[0])[1], '16 measured peaks selected by strength and interval consistency; unverified.'


def beep_review(review_root, out, corrections_path=None):
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Refusing to overwrite non-empty output directory: {out}')
    source_manifest = json.loads((review_root / 'review_manifest.json').read_text())
    chunks = list(csv.DictReader((review_root / 'chunks.csv').open()))
    corrections = json.loads(corrections_path.read_text()) if corrections_path else {}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'chunks').mkdir()
    annotations, review_rows = [], []
    for chunk in chunks:
        audio, rate = sf.read(review_root / chunk['review_wav'], always_2d=True, dtype='float32')
        candidates = onset_candidates(audio, rate)
        selection_note = 'Spectral-change candidate; may be missed/extra or mistimed.'
        if 'UpDownAscend' in chunk['source_file']:
            candidates, selection_note = strum_candidates(audio, rate)
        correction = corrections.get(chunk['chunk_id'], {})
        excluded_times = correction.get('exclude_chunk_times_s', [])
        candidates = [(time, strength) for time, strength in candidates
                      if not any(abs(time - excluded) < .002 for excluded in excluded_times)]
        if 'replace_chunk_times_s' in correction:
            candidates = [(float(time), 0.) for time in correction['replace_chunk_times_s']]
        replacement_events = correction.get('replacement_events', [])
        if replacement_events:
            candidates = [(float(event['chunk_time_s']), 0.) for event in replacement_events]
            selection_note = correction.get('basis', 'Replacement times remain unverified.')
        candidate_times = [time for time, _ in candidates]
        if candidate_times != sorted(set(candidate_times)) or any(
                time < 0 or time >= len(audio) / rate for time in candidate_times):
            raise ValueError(f'Invalid candidate times in {chunk["chunk_id"]}')
        stereo = np.zeros((len(audio), 2), dtype=np.float32)
        stereo[:, 0] = audio.mean(axis=1)
        tone_times = np.arange(round(.025 * rate)) / rate
        tone = .65 * np.sin(2 * np.pi * 1200 * tone_times) * np.sin(np.pi * tone_times / .025)**2
        for number, (local_time, prominence) in enumerate(candidates):
            first = round(local_time * rate)
            count = min(len(tone), len(audio) - first)
            stereo[first:first + count, 1] += tone[:count]
            annotations.append({
                'source_file': chunk['source_file'], 'source_sha256': chunk['source_sha256'],
                'event_id': f'{chunk["chunk_id"]}_{number:03d}',
                'start_s': round(float(chunk['source_start_s']) + local_time, 6),
                'target_s': '', 'event_type': 'candidate', 'attack_type': '',
                'pitches_midi': '', 'pitches_before_midi': '', 'strings': '', 'frets': '',
                'direction': '', 'group_id': chunk['chunk_id'], 'status': 'unverified',
                'reviewer_notes': selection_note,
                'chunk_time_s': round(local_time, 6), 'spectral_prominence': prominence,
            })
            if replacement_events:
                event = replacement_events[number]
                for field in ('event_type', 'attack_type', 'pitches_midi', 'pitches_before_midi', 'strings', 'frets'):
                    annotations[-1][field] = event.get(field, '')
                if 'target_chunk_time_s' in event:
                    annotations[-1]['target_s'] = round(float(chunk['source_start_s']) + event['target_chunk_time_s'], 6)
        filename = f'chunks/{Path(chunk["review_wav"]).stem}_beeps.wav'
        sf.write(out / filename, stereo, rate, subtype='PCM_24')
        expected = 16 if 'UpDownAscend' in chunk['source_file'] else (
            24 if 'APullOffAscend' in chunk['source_file'] else '')
        review_rows.append({**chunk, 'beep_wav': filename, 'candidate_count': len(candidates),
                            'expected_count': expected, 'status': 'unverified',
                            'selection_note': selection_note, 'review_correction': json.dumps(correction)})
    with (out / 'annotations.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*ANNOTATION_FIELDS, 'chunk_time_s', 'spectral_prominence'])
        writer.writeheader()
        writer.writerows(annotations)
    with (out / 'chunks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    (out / 'review_manifest.json').write_text(json.dumps({
        'source_review': str(review_root.resolve()), 'archive_sha256': source_manifest['archive_sha256'],
        'channels': {'left': 'Recording, constant gain inherited from source review',
                     'right': '25 ms 1200 Hz beeps at candidate onset times; no intentional lead'},
        'method': 'Offline spectral-change peaks; 4 ms hop, 16 ms centered window; 120 ms peak separation.',
        'release_filter': 'Following 30 ms RMS must be at least half the preceding 20 ms RMS.',
        'labels': 'All candidates unverified; counts are not forced to expected performance structure.',
        'slides': 'Use explicit pitch-track replacements when supplied; estimated start/arrival times remain unverified.',
        'direction_and_pitch': 'Not assigned before candidate sequence is verified.',
        'time_reference': 'start_s is original source time; chunk_time_s is local preview time.',
        'candidate_count': len(annotations), 'chunk_count': len(chunks),
        'strums': '16 measured peaks with consistent intervals; no synthetic timestamps. Unresolved takes retain candidates.',
        'review_corrections': corrections,
    }, indent=2))
    print(f'Saved {len(annotations)} unverified candidates and {len(chunks)} stereo previews: {out.resolve()}')


def onset2_review(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if args.out.exists():
        raise SystemExit(f'Refusing to overwrite review: {args.out}')
    descriptions = {
        'singlepick': 'Picked notes: review every deliberate attack, including weak and repeated notes.',
        'updownstrums': 'Each deliberate down/up strum is one event, not one event per string.',
        'chordslides': 'Two events per slide: initial picked chord and established destination chord. '
                       'Manually mark movement start and destination arrival; intermediate changes are not new events.',
        'natural': 'Review all intended musical events; identify technique manually where possible.',
        'ringmute': 'Initial attacks count; ringing, release and muting do not.',
        'quietnoise': 'User confirms zero intended events: idle, handling and string contact throughout.',
    }
    chunks, annotations, sources = [], [], {}
    args.out.mkdir(parents=True)
    (args.out / 'chunks').mkdir()
    with ZipFile(args.archive) as archive:
        for member in sorted(archive.namelist()):
            if Path(member).suffix.lower() != '.wav':
                continue
            stem = Path(member).stem
            if stem not in descriptions:
                raise ValueError(f'Unexpected recording: {member}')
            payload = archive.read(member)
            audio, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
            mono = audio.mean(1)
            duration = len(audio) / rate
            digest = sha256(payload)
            gain = 1. if stem == 'quietnoise' else min(.8 / max(float(abs(mono).max()), 1e-12), 100.)
            if stem == 'quietnoise':
                proposed = []
            elif args.review_method == 'valley':
                proposed = (combined_onset_candidates(audio, rate, min_rise_db=args.min_rise_db) if args.legato
                            else multiband_candidates(audio, rate, min_rise_db=args.min_rise_db))
            else:
                proposed = onset_candidates(audio, rate, .08, args.review_prominence)
            sources[member] = {'sha256': digest, 'duration_s': duration, 'samples': len(audio),
                               'sample_rate_hz': rate, 'description': descriptions[stem],
                               'review_gain': gain, 'intended_events': 0 if stem == 'quietnoise' else None,
                               'label_basis': 'user-confirmed no intended events' if stem == 'quietnoise' else 'unverified'}
            for number, first in enumerate(range(0, len(audio), 10 * rate)):
                last = min(first + 10 * rate, len(audio))
                chunk_id = f'{stem}_{number:03d}'
                start, stop = first / rate, last / rate
                local = [(time, strength) for time, strength in proposed if first <= round(time * rate) < last]
                segment = mono[first:last] * gain
                beeps = np.zeros(len(segment), np.float32)
                for event_number, (time, strength) in enumerate(local):
                    event_id = f'{chunk_id}_P{event_number:02d}'
                    offset = round(time * rate) - first
                    count = min(round(.025 * rate), len(segment) - offset)
                    beeps[offset:offset + count] += .3 * np.hanning(count) * np.sin(
                        2 * np.pi * 1200 * np.arange(count) / rate)
                    annotations.append(dict.fromkeys(ANNOTATION_FIELDS, '') | {
                        'source_file': member, 'source_sha256': digest, 'event_id': event_id,
                        'start_s': round(time, 6), 'group_id': chunk_id, 'event_type': 'candidate',
                        'status': 'unverified', 'reviewer_notes': 'Timing suggestion only; add missing events, '
                        'remove extras, and mark slide arrival explicitly.'})
                sf.write(args.out / 'chunks' / f'{chunk_id}_original.wav', segment, rate, subtype='PCM_24')
                sf.write(args.out / 'chunks' / f'{chunk_id}_beeps.wav', np.column_stack([segment, beeps]),
                         rate, subtype='PCM_24')
                sf.write(args.out / 'chunks' / f'{chunk_id}_beeps_quarter_speed.wav', np.column_stack([segment, beeps]),
                         rate // 4, subtype='PCM_24')
                sf.write(args.out / 'chunks' / f'{chunk_id}_guitar_quarter_speed.wav', segment,
                         rate // 4, subtype='PCM_24')
                sf.write(args.out / 'chunks' / f'{chunk_id}_beeps_only_quarter_speed.wav', beeps,
                         rate // 4, subtype='PCM_24')
                figure, axes = plt.subplots(2, 1, figsize=(16, 5), sharex=True)
                step = max(1, round(rate / 2000))
                axes[0].plot(np.arange(first, last, step) / rate, segment[::step], linewidth=.5, color='#37474f')
                axes[0].set_ylabel('Audio (listening gain)')
                for event_number, (time, _) in enumerate(local):
                    axes[0].axvline(time, color='#b77b13', linewidth=.8)
                    axes[0].text(time, .85, f'P{event_number:02d}', rotation=90, fontsize=7, va='top')
                axes[0].set_ylim(-1, 1)
                frequency, times, spectrum = stft(segment, rate, nperseg=2048, noverlap=1536)
                mesh = axes[1].pcolormesh(start + times, frequency,
                    20 * np.log10(np.maximum(abs(spectrum), 1e-8)), vmin=-90, vmax=-15,
                    shading='auto', cmap='magma')
                axes[1].set(yscale='log', ylim=(60, 7000), xlim=(start, stop),
                            ylabel='Frequency (Hz)', xlabel='Original source time (s)')
                figure.suptitle(f'{chunk_id} | {start:.3f}-{stop:.3f}s | UNVERIFIED SUGGESTIONS, NOT DETECTOR RESULTS')
                figure.text(.5, .01, descriptions[stem], ha='center', fontsize=9)
                figure.subplots_adjust(bottom=.14, hspace=.15)
                figure.colorbar(mesh, ax=list(axes), label='dB (after listening gain)')
                figure.savefig(args.out / 'chunks' / f'{chunk_id}.png', dpi=120)
                plt.close(figure)
                chunks.append({'chunk_id': chunk_id, 'source_file': member, 'source_sha256': digest,
                    'source_start_s': start, 'source_end_s': stop, 'source_first_sample': first,
                    'source_last_sample': last, 'candidate_count': len(local), 'status': 'unverified',
                    'original_wav': f'chunks/{chunk_id}_original.wav', 'beep_wav': f'chunks/{chunk_id}_beeps.wav',
                    'quarter_speed_beep_wav': f'chunks/{chunk_id}_beeps_quarter_speed.wav',
                    'quarter_speed_guitar_wav': f'chunks/{chunk_id}_guitar_quarter_speed.wav',
                    'quarter_speed_beeps_only_wav': f'chunks/{chunk_id}_beeps_only_quarter_speed.wav',
                    'diagram': f'chunks/{chunk_id}.png'})
    for filename, rows, fields in (('annotations.csv', annotations, ANNOTATION_FIELDS),
                                    ('chunks.csv', chunks, list(chunks[0]))):
        with (args.out / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (args.out / 'review_manifest.json').write_text(json.dumps({
        'archive': str(args.archive.resolve()), 'archive_sha256': sha256(args.archive.read_bytes()),
        'sources': sources, 'chunk_count': len(chunks), 'candidate_count': len(annotations),
        'split': 'Contiguous non-overlapping 10s chunks, full original duration retained.',
        'purpose': 'Held-out label review only. No model inference, training or threshold selection.',
        'candidate_method': (
            f'Annotation envelope aid: 10ms RMS level must rise >= {args.min_rise_db:g} dB out of a preceding dip '
            '(>= 6 dB within 10ms, or >= 9 dB total if gradual) and stay up; onset at 20% of rise. Plus a >3 kHz '
            'pass for bright re-strums that choke a ringing chord. 80ms grouping.'
            if args.review_method == 'valley' else
            f'Annotation spectral-change aid; 80ms peak spacing, prominence share {args.review_prominence:g}.')
            + ' May miss events without a dip (legato, slides) and slide arrivals; inspect original audio too.',
        'candidate_settings': {'method': args.review_method, 'min_rise_db': args.min_rise_db}
            if args.review_method == 'valley' else
            {'method': args.review_method, 'separation_s': .08, 'prominence_share': args.review_prominence},
        'channels': 'Stereo beep WAV: guitar left, 25ms beep right at suggestion time; no lead. '
                    '1200 Hz beep = onset suggestion from energy-rise or harmonic-change evidence (picks, strums, '
                    'hammer-ons, pull-offs share one event type). '
                'Quarter-speed stereo and separate guitar-only / beep-only WAVs hold identical samples at rate/4: '
                'source time = playback time / 4.',
        'slide_fields': 'Initial pick: start_s=pick time. Destination event: event_type=slide_arrival, '
                        'start_s=movement start, target_s=arrival; link both via group_id. All require approval.',
        'settings': 'User confirms fixed gain and pickup settings across recordings.',
    }, indent=2))
    print(f'Saved {len(chunks)} sections and {len(annotations)} UNVERIFIED suggestions: {args.out.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('recordings/onset.zip'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/onset_label_review_silence_20261110'))
    parser.add_argument('--beep-review', type=Path, help='Build candidate beep previews from an existing review pack')
    parser.add_argument('--corrections', type=Path, help='JSON recording explicit review exclusions or replacement times')
    parser.add_argument('--onset2', action='store_true', help='Prepare held-out onset2 audio and annotation review')
    parser.add_argument('--review-prominence', type=float, default=.12,
                        help='Onset2 annotation peak prominence share; larger values produce fewer suggestions (default: .12)')
    parser.add_argument('--review-method', choices=('valley', 'spectral'), default='valley',
                        help='Onset2 suggestion method: envelope dip-then-rise (default) or spectral change')
    parser.add_argument('--no-legato', dest='legato', action='store_false',
                        help='Valley method: energy-rise suggestions only, without harmonic-change onsets')
    parser.add_argument('--min-rise-db', type=float, default=6.,
                        help='Valley method: minimum level rise out of the preceding dip (default: 6 dB)')
    args = parser.parse_args()
    if args.onset2:
        if not 0 < args.review_prominence <= 1:
            parser.error('--review-prominence must be greater than zero and at most one')
        return onset2_review(args)
    if args.beep_review is not None:
        beep_review(args.beep_review, args.out, args.corrections)
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f'Refusing to overwrite non-empty output directory: {args.out}')

    archive_digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    chunk_dir = args.out / 'chunks'
    chunk_dir.mkdir()
    chunks = []
    source_metadata = {}
    with ZipFile(args.archive) as source_zip:
        names = set(source_zip.namelist())
        missing = sorted(set(RECORDINGS) - names)
        if missing:
            raise SystemExit(f'Missing expected recording(s): {missing}')
        for member, description in RECORDINGS.items():
            payload = source_zip.read(member)
            digest = sha256(payload)
            audio, rate = sf.read(BytesIO(payload), always_2d=True, dtype='float32')
            peak = float(np.max(np.abs(audio)))
            gain = min(TARGET_PEAK / max(peak, 1e-12), 100.)
            duration = len(audio) / rate
            boundaries, gaps = ([0., duration], [])
            if 'UpDownAscend' in member:
                boundaries, gaps = take_boundaries(audio, rate)
            source_metadata[member] = {
                'description': description,
                'sha256': digest,
                'sample_rate_hz': rate,
                'channels': audio.shape[1],
                'duration_s': round(duration, 6),
                'review_gain_db': round(20 * np.log10(gain), 2),
                'split_method': 'silence_midpoints' if gaps else 'whole_recording',
                'candidate_take_count': len(boundaries) - 1,
                'silence_gaps_s': gaps,
            }
            for number, (start_s, end_s) in enumerate(zip(boundaries, boundaries[1:])):
                first, last = round(start_s * rate), round(end_s * rate)
                filename = f'{Path(member).stem}_chunk{number:03d}.wav'
                sf.write(chunk_dir / filename, audio[first:last] * gain, rate, subtype='PCM_16')
                chunks.append({
                    'chunk_id': f'{Path(member).stem}_{number:03d}',
                    'source_file': member,
                    'source_sha256': digest,
                    'source_start_s': round(start_s, 6),
                    'source_end_s': round(end_s, 6),
                    'review_wav': f'chunks/{filename}',
                    'review_gain_db': round(20 * np.log10(gain), 2),
                })

    with (args.out / 'chunks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chunks[0]))
        writer.writeheader()
        writer.writerows(chunks)
    with (args.out / 'annotations.csv').open('w', newline='') as stream:
        csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS).writeheader()

    guide = {
        'archive': str(args.archive.resolve()),
        'archive_sha256': archive_digest,
        'recordings': source_metadata,
        'ignored_members': list(IGNORED),
        'not_recorded': ['Low-E ascending pull-off sample'],
        'review_rules': [
            'Chunk WAVs are listening copies with one constant gain per source; source files are unchanged.',
            'Enter all event times in annotations.csv as seconds from the original source recording.',
            'Each strum is one grouped event; list its newly attacked pitches and use direction down or up.',
            'For slides, set start_s to slide start, target_s to the fret-7 arrival, and list before/after pitches.',
            'Keep candidate labels unverified until heard and confirmed; do not infer missing attacks from DSP proposals.',
            'Strum chunks split at sustained-silence midpoints; no overlap or source audio is omitted.',
            'Take numbers are provisional, not verified fret labels; other recordings remain whole.',
        ],
        'silence_settings': {'threshold_dbfs': SILENCE_DB, 'minimum_s': SILENCE_MIN_S,
                             'bridge_s': SILENCE_BRIDGE_S},
        'annotation_fields': list(ANNOTATION_FIELDS),
        'chunks_csv': 'chunks.csv',
        'annotations_csv': 'annotations.csv',
    }
    (args.out / 'review_manifest.json').write_text(json.dumps(guide, indent=2))
    print(f'Prepared {len(chunks)} review chunks for {len(source_metadata)} recordings.')
    print(f'Saved {args.out.resolve()}')


if __name__ == '__main__':
    main()