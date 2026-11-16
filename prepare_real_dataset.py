#!/usr/bin/env python3
"""Prepare labelled 640 ms examples from the realchords pickup archive."""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "recordings/realchords/pickup"
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 12288
FRAME_SAMPLES = 160

SINGLE_STARTS = {
    "singlenotesascendA": 45,
    "singlenotesascendB": 59,
    "singlenotesascendB_v2": 59,
    "singlenotesascendD": 50,
    "singlenotesascendEhigh": 64,
    "singlenotesascendElow": 40,
    "singlenotesascendG": 55,
    "singlenotesascendG_v2": 55,
}
SPLITS = {
    "singlenotesascendA": "train",
    "singlenotesascendB": "train",
    "singlenotesascendB_v2": "test",
    "singlenotesascendD": "train",
    "singlenotesascendEhigh": "train",
    "singlenotesascendElow": "train",
    "singlenotesascendG": "train",
    "singlenotesascendG_v2": "validation",
    "shapeEascend": "train",
    "shapeAascend": "test",
    "powerEascend": "train",
    "powerAascend": "validation",
    "A": "train",
    "C": "train",
    "Dm7": "test",
    "C#aug": "validation",
}
CHORDS = {
    "A": ("triad", "A major", {9, 1, 4}),
    "C": ("triad", "C major", {0, 4, 7}),
    "Dm7": ("tetrad", "D minor 7", {2, 5, 9, 0}),
    "C#aug": ("triad", "C# augmented", {1, 5, 9}),
}


def load_mono(path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, dtype=np.float32)
    return audio


def active_regions(audio, floor=0.002, min_duration=0.7):
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=FRAME_SAMPLES,
                              center=True)[0]
    active = rms > max(floor, float(rms.max()) * 0.035)
    gap_limit = round(0.20 * SAMPLE_RATE / FRAME_SAMPLES)
    index = 1
    while index < len(active):
        if active[index - 1] and not active[index]:
            end = index
            while end < len(active) and not active[end] and end - index <= gap_limit:
                end += 1
            if end < len(active) and active[end] and end - index <= gap_limit:
                active[index:end] = True
            index = end
        else:
            index += 1
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(max(0, int(start * FRAME_SAMPLES)),
             min(len(audio), int(end * FRAME_SAMPLES)))
            for start, end in zip(starts, ends)
            if (end - start) * FRAME_SAMPLES / SAMPLE_RATE >= min_duration]


def crop_window(audio, start):
    start = int(round(start))
    output = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    source_start = max(0, start)
    source_end = min(len(audio), start + WINDOW_SAMPLES)
    if source_end > source_start:
        output[source_start - start:source_end - start] = audio[source_start:source_end]
    return output


def event_windows(audio, region, count=2):
    start, end = region
    duration = end - start
    if duration <= WINDOW_SAMPLES:
        return [crop_window(audio, (start + end - WINDOW_SAMPLES) / 2)]
    fractions = (0.38, 0.68) if count == 2 else (0.5,)
    result = []
    for fraction in fractions:
        center = start + fraction * duration
        crop_start = min(max(center - WINDOW_SAMPLES / 2, start), end - WINDOW_SAMPLES)
        result.append(crop_window(audio, crop_start))
    return result


def make_examples(stem, audio):
    regions = active_regions(audio)
    examples = []
    if stem in SINGLE_STARTS:
        if len(regions) != 23:
            raise ValueError(f"{stem}: expected 23 ascending note events, found {len(regions)}")
        start_midi = SINGLE_STARTS[stem]
        for event_index, region in enumerate(regions):
            midi = start_midi + event_index
            target = {midi % 12}
            examples.extend((window, "single", f"{stem}:note:{event_index:02d}",
                             f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}", target,
                             event_index)
                            for window in event_windows(audio, region))
        return examples, stem

    if stem in ("shapeEascend", "shapeAascend", "powerEascend", "powerAascend"):
        if len(regions) != 12:
            raise ValueError(f"{stem}: expected 12 transposed chord events, found {len(regions)}")
        root_start = 4 if stem.endswith("Eascend") else 9
        is_power = stem.startswith("power")
        category = "power" if is_power else "shape"
        intervals = (0, 7) if is_power else (0, 4, 7)
        for event_index, region in enumerate(regions):
            root = (root_start + event_index) % 12
            target = {(root + interval) % 12 for interval in intervals}
            label = f"{NOTE_NAMES[root]} {'power' if is_power else 'major shape'}"
            examples.extend((window, category, f"{stem}:event:{event_index:02d}",
                             label, target, event_index)
                            for window in event_windows(audio, region))
        return examples, stem

    if stem in CHORDS:
        category, label, target = CHORDS[stem]
        for event_index, region in enumerate(regions):
            examples.extend((window, category, f"{stem}:event:{event_index:02d}",
                             label, target, event_index)
                            for window in event_windows(audio, region))
        return examples, stem

    raise ValueError(f"No confirmed label rule for {stem}")


def make_noise_examples(audio):
    examples = []
    stride = SAMPLE_RATE
    for start in range(0, len(audio) - WINDOW_SAMPLES + 1, stride):
        block = audio[start:start + WINDOW_SAMPLES]
        block_id = start // (8 * SAMPLE_RATE)
        split = {0: "train", 1: "train", 2: "validation", 3: "test"}[block_id % 4]
        examples.append((block, "none", f"noise:block:{block_id:02d}", "none", set(),
                         start // stride, split))
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT / "dataset_real")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} already exists and is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "examples"
    wav_dir.mkdir()
    rows = []
    count = 0
    for path in sorted(args.source.glob("*.mp3")):
        stem = path.stem
        audio = load_mono(path)
        if stem == "noise":
            items = make_noise_examples(audio)
            group = "noise"
        else:
            items, group = make_examples(stem, audio)
        split = SPLITS.get(stem)
        if stem != "noise" and split is None:
            raise ValueError(f"No split assigned for {stem}")
        for item in items:
            window, category, voicing, label, target, event_index, *extra = item
            item_split = extra[0] if extra else split
            split_group = voicing if category == "none" else group
            filename = f"{count:05d}_{stem}.wav"
            sf.write(wav_dir / filename, window, SAMPLE_RATE, subtype="PCM_24")
            pcs = " ".join(NOTE_NAMES[index] for index in sorted(target))
            rows.append({
                "path": f"examples/{filename}", "label": label, "category": category,
                "voicing_id": voicing, "split_group": split_group, "split": item_split,
                "pitch_classes": pcs, "midi_notes": "", "source_file": path.name,
                "event_index": event_index,
            })
            count += 1
        print(f"{stem:28} {len(items):3d} examples -> {split or 'time-block split'}", flush=True)
    with (args.out / "labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} windows to {args.out}")
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        print(f"  {split:10} {len(selected):4d} windows, "
              f"{len({row['split_group'] for row in selected})} groups")


if __name__ == "__main__":
    main()
