#!/usr/bin/env python3
"""Score onset + pitch-class predictions against a hand-labelled take.

Label statuses: confirmed (attack and pitch required), pitch_optional (attack required; pitch may be
none or the labelled one), event_optional (attack optional; if found, pitch may be none or the labelled one).
"""

import argparse
import csv
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
STATUSES = ('confirmed', 'pitch_optional', 'event_optional')
LEGATO = ('hammer_on', 'pull_off', 'slide_arrival')
MATCH_S = .06


def pitch_set(text):
    classes = frozenset(text.split()) - {'-'}
    unknown = classes - set(NAMES)
    if unknown:
        raise ValueError(f'Unknown pitch classes: {sorted(unknown)}')
    return classes


def read_labels(path):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    labels = []
    for index, row in enumerate(rows):
        if row['status'] not in STATUSES:
            raise ValueError(f'{path}: unsupported status {row["status"]!r} at {row["time_s"]} s')
        classes = pitch_set(row['pitch_classes'])
        accepted = {classes}
        # A slide midpoint may be reported with the passing or the arrival pitches.
        if row['technique'] == 'slide_passing':
            arrival = next((later for later in rows[index + 1:] if later['technique'] == 'slide_arrival'), None)
            if arrival:
                accepted.add(pitch_set(arrival['pitch_classes']))
        labels.append({'time': float(row['time_s']), 'classes': classes, 'accepted': accepted,
                       'technique': row['technique'], 'status': row['status']})
    return labels


def read_predictions(path, column='pitch_classes'):
    with open(path) as stream:
        return [(float(row['onset_s']), pitch_set(row[column])) for row in csv.DictReader(stream)]


def match(labels, predictions, tolerance=MATCH_S):
    """One-to-one label -> prediction pairs within tolerance, minimising total time error."""
    if not labels or not predictions:
        return {}
    cost = np.abs(np.subtract.outer([label['time'] for label in labels], [time for time, _ in predictions]))
    outside = cost > tolerance
    rows, columns = linear_sum_assignment(np.where(outside, 1e6, cost))
    return {int(row): int(column) for row, column in zip(rows, columns) if not outside[row, column]}


def score(labels, predictions, tolerance=MATCH_S):
    pairs = match(labels, predictions, tolerance)
    groups = {name: {'onsets_required': 0, 'onsets_found': 0, 'pitch_events': 0, 'pitch_events_found': 0,
                     'pitch_exact_when_found': 0, 'end_to_end_exact': 0, 'notes_correct': 0, 'notes_missed': 0,
                     'notes_false': 0}
              for name in ('all', 'pick', 'legato')}
    optional = {'pitch_optional': {'no_pitch': 0, 'labelled_pitch': 0, 'wrong_pitch': 0, 'not_detected': 0},
                'event_optional': {'no_pitch': 0, 'labelled_pitch': 0, 'wrong_pitch': 0, 'not_detected': 0}}
    events = []
    false_notes = 0
    for index, label in enumerate(labels):
        found = index in pairs
        predicted = predictions[pairs[index]][1] if found else frozenset()
        group = groups['legato' if label['technique'] in LEGATO else 'pick']
        outcome = 'ok'
        if label['status'] == 'confirmed':
            exact = found and predicted == label['classes']
            correct = len(predicted & label['classes'])
            wrong = len(predicted - label['classes'])
            for target in (group, groups['all']):
                target['onsets_required'] += 1
                target['onsets_found'] += found
                target['pitch_events'] += 1
                target['pitch_events_found'] += found
                target['pitch_exact_when_found'] += exact
                target['end_to_end_exact'] += exact
                target['notes_correct'] += correct
                target['notes_missed'] += len(label['classes']) - correct
                target['notes_false'] += wrong
            false_notes += wrong
            outcome = 'exact' if exact else ('missed_onset' if not found else 'wrong_pitch')
        else:
            if label['status'] == 'pitch_optional':
                for target in (group, groups['all']):
                    target['onsets_required'] += 1
                    target['onsets_found'] += found
            tally = optional[label['status']]
            allowed = frozenset().union(*label['accepted'])
            if not found:
                kind = 'not_detected'
            elif not predicted:
                kind = 'no_pitch'
            elif predicted <= allowed:
                kind = 'labelled_pitch'
            else:
                kind = 'wrong_pitch'
                wrong = len(predicted - allowed)
                false_notes += wrong
                for target in (group, groups['all']):
                    target['notes_false'] += wrong
            tally[kind] += 1
            outcome = 'missed_onset' if kind == 'not_detected' and label['status'] == 'pitch_optional' else kind
        events.append({'time_s': label['time'], 'status': label['status'], 'technique': label['technique'],
                       'truth': ' '.join(sorted(label['classes'], key=NAMES.index)) or '-',
                       'detected_s': round(predictions[pairs[index]][0], 3) if found else '',
                       'predicted': ' '.join(sorted(predicted, key=NAMES.index)) or '-' if found else '',
                       'outcome': outcome})
    matched = set(pairs.values())
    extras = [(time, classes) for index, (time, classes) in enumerate(predictions) if index not in matched]
    extra_notes = sum(len(classes) for _, classes in extras)
    groups['all']['notes_false'] += extra_notes
    false_notes += extra_notes
    return {'groups': groups, 'optional': optional, 'false_notes_total': false_notes,
            'extra_detections': len(extras), 'extra_detections_with_pitch': sum(1 for _, classes in extras if classes),
            'extras': [(round(time, 3), ' '.join(sorted(classes, key=NAMES.index)) or '-') for time, classes in extras],
            'events': events}


def summary_lines(result):
    lines = []
    for name in ('all', 'pick', 'legato'):
        group = result['groups'][name]
        lines.append(f"{name:6s} attacks found {group['onsets_found']}/{group['onsets_required']}"
                     f" | pitch exact when found {group['pitch_exact_when_found']}/{group['pitch_events_found']}"
                     f" | end-to-end exact {group['end_to_end_exact']}/{group['pitch_events']}"
                     f" | notes correct {group['notes_correct']} missed {group['notes_missed']} false {group['notes_false']}")
    for status, tally in result['optional'].items():
        lines.append(f"{status}: " + ', '.join(f'{kind} {count}' for kind, count in tally.items()))
    lines.append(f"extra detections {result['extra_detections']} (with pitch {result['extra_detections_with_pitch']})"
                 f" | false notes total {result['false_notes_total']}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels')
    parser.add_argument('predictions', nargs='+', help='CSV with onset_s and a pitch-class column ("-" = no pitch)')
    parser.add_argument('--column', default='pitch_classes')
    parser.add_argument('--tolerance', type=float, default=MATCH_S)
    parser.add_argument('--json', help='Write full results, including per-event outcomes, to this file')
    args = parser.parse_args()
    labels = read_labels(args.labels)
    results = {}
    for path in args.predictions:
        results[path] = score(labels, read_predictions(path, args.column), args.tolerance)
        print(path)
        for line in summary_lines(results[path]):
            print('  ' + line)
    if args.json:
        with open(args.json, 'w') as stream:
            json.dump(results, stream, indent=2)


if __name__ == '__main__':
    main()
