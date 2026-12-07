"""Checks for the labelled-take scorer, covering each agreed scoring rule."""

import csv
import tempfile
import unittest
from pathlib import Path

from score_labelled_take import read_labels, score

HEADER = ['time_s', 'label_as_given', 'scientific_pitch', 'pitch_classes', 'technique', 'status', 'note']
REF_LABELS = Path('artifacts/ref_labels_20261119/labels.csv')


def labels_from(rows):
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for time, classes, technique, status in rows:
            writer.writerow([time, '', '', classes, technique, status, ''])
    try:
        return read_labels(stream.name)
    finally:
        Path(stream.name).unlink()


def p(time, text):
    return time, frozenset(text.split()) - {'-'}


class ScorerTests(unittest.TestCase):
    def test_confirmed_needs_onset_and_exact_pitch(self):
        labels = labels_from([(1.0, 'D', 'pick', 'confirmed'), (2.0, 'C# D', 'pick', 'confirmed'),
                              (3.0, 'A', 'pick', 'confirmed')])
        result = score(labels, [p(1.01, 'D'), p(2.0, 'C#')])
        group = result['groups']['all']
        self.assertEqual((group['onsets_found'], group['onsets_required']), (2, 3))
        self.assertEqual((group['pitch_exact_when_found'], group['pitch_events_found']), (1, 2))
        self.assertEqual(group['end_to_end_exact'], 1)
        self.assertEqual((group['notes_correct'], group['notes_missed'], group['notes_false']), (2, 2, 0))

    def test_pitch_optional_requires_onset_but_not_pitch(self):
        labels = labels_from([(1.0, 'G#', 'pick', 'pitch_optional'), (2.0, 'G#', 'pick', 'pitch_optional'),
                              (3.0, 'G#', 'pick', 'pitch_optional'), (4.0, 'G#', 'pick', 'pitch_optional')])
        result = score(labels, [p(1.0, '-'), p(2.0, 'G#'), p(3.0, 'A')])
        group = result['groups']['all']
        self.assertEqual((group['onsets_found'], group['onsets_required']), (3, 4))
        self.assertEqual(group['pitch_events'], 0)
        self.assertEqual(result['optional']['pitch_optional'],
                         {'no_pitch': 1, 'labelled_pitch': 1, 'wrong_pitch': 1, 'not_detected': 1})
        self.assertEqual(result['false_notes_total'], 1)

    def test_event_optional_is_never_required(self):
        labels = labels_from([(1.0, 'F#', 'pick', 'event_optional'), (2.0, 'F#', 'pick', 'event_optional')])
        result = score(labels, [p(2.0, 'B')])
        self.assertEqual(result['groups']['all']['onsets_required'], 0)
        self.assertEqual(result['optional']['event_optional']['not_detected'], 1)
        self.assertEqual(result['optional']['event_optional']['wrong_pitch'], 1)
        self.assertEqual(result['false_notes_total'], 1)

    def test_slide_midpoint_accepts_passing_or_arrival_pitches(self):
        rows = [(1.0, 'D# G', 'slide_passing', 'event_optional'), (1.06, 'E G#', 'slide_arrival', 'confirmed')]
        for reported in ('D# G', 'E G#'):
            result = score(labels_from(rows), [p(1.0, reported), p(1.06, 'E G#')])
            self.assertEqual(result['optional']['event_optional']['labelled_pitch'], 1, reported)
            self.assertEqual(result['false_notes_total'], 0, reported)

    def test_legato_is_reported_separately(self):
        labels = labels_from([(1.0, 'D', 'pick', 'confirmed'), (1.2, 'E', 'hammer_on', 'confirmed')])
        result = score(labels, [p(1.0, 'D')])
        self.assertEqual(result['groups']['pick']['end_to_end_exact'], 1)
        self.assertEqual((result['groups']['legato']['onsets_found'], result['groups']['legato']['onsets_required']),
                         (0, 1))

    def test_extra_detection_with_pitch_is_false_notes(self):
        labels = labels_from([(1.0, 'D', 'pick', 'confirmed')])
        result = score(labels, [p(1.0, 'D'), p(1.5, 'A C'), p(2.0, '-')])
        self.assertEqual((result['extra_detections'], result['extra_detections_with_pitch']), (2, 1))
        self.assertEqual(result['false_notes_total'], 2)

    def test_close_events_match_one_to_one(self):
        labels = labels_from([(1.0, 'D', 'pick', 'confirmed'), (1.06, 'E', 'pick', 'confirmed')])
        result = score(labels, [p(1.03, 'D'), p(1.07, 'E')])
        self.assertEqual(result['groups']['all']['end_to_end_exact'], 2)
        self.assertEqual(result['extra_detections'], 0)

    def test_ref_labels_score_perfectly_against_themselves(self):
        labels = read_labels(REF_LABELS)
        result = score(labels, [(label['time'], label['classes']) for label in labels])
        group = result['groups']['all']
        self.assertEqual(group['onsets_found'], group['onsets_required'])
        self.assertEqual(group['end_to_end_exact'], group['pitch_events'])
        self.assertEqual((group['notes_missed'], result['false_notes_total'], result['extra_detections']), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
