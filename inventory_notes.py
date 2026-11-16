"""Read-only inventory of recorded A/C/D notes by source, position, take, and level."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path('recordings/realchords')
CLASSES = {9: 'A', 0: 'C', 2: 'D'}
STRINGS = {1: 'low E', 2: 'A', 3: 'D', 4: 'G', 5: 'B', 6: 'high E'}


def number(value):
    return float(value) if value not in ('', None) else None


def load():
    rows = []
    root = BASE / 'pickup_long_notes'
    for row in csv.DictReader((root / 'notes_full.csv').open()):
        rows.append({'source': 'sustained_full', 'file': str(root / row['file']), 'track': row['track'],
                     'string': int(row['string']), 'fret': int(row['fret']), 'midi': int(row['midi']),
                     'take': int(row['pick_index']), 'length_s': float(row['length_s']),
                     'audible_s': number(row['audible_to_s']), 'attack_dbfs': number(row['attack_peak_dbfs']),
                     'pitch_error_cents': number(row['pitch_error_cents'])})
    picks = defaultdict(list)
    for row in csv.DictReader((root / 'repick_picks.csv').open()):
        picks[row['file']].append(row)
    for row in csv.DictReader((root / 'repick_clips.csv').open()):
        rows.append({'source': 'repick_clip', 'file': str(root / row['file']), 'track': row['track'],
                     'string': int(row['string']), 'fret': int(row['fret']), 'midi': int(row['midi']),
                     'take': 0, 'length_s': float(row['length_s']), 'audible_s': float(row['length_s']),
                     'attack_dbfs': number(row['attack_peak_dbfs']),
                     'pitch_error_cents': number(row['pitch_error_cents']), 'picks': len(picks[row['file']])})
    notes = BASE / 'pickup_notes'
    for row in csv.DictReader((notes / 'notes.csv').open()):
        rows.append({'source': 'short_single', 'file': str(notes / row['file']), 'track': row['track'],
                     'string': int(row['string']), 'fret': int(row['fret']), 'midi': int(row['midi']),
                     'take': 0, 'length_s': float(row['length_s']), 'audible_s': float(row['length_s']),
                     'attack_dbfs': number(row['attack_peak_dbfs']),
                     'pitch_error_cents': number(row['pitch_error_cents'])})
    return rows


def spread(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {'n': len(values), 'min': round(min(values), 1), 'median': round(float(np.median(values)), 1),
            'max': round(max(values), 1), 'std': round(float(np.std(values)), 1)}


def main():
    rows = [row for row in load() if row['midi'] % 12 in CLASSES]
    for row in rows:
        row['pitch_class'] = CLASSES[row['midi'] % 12]
        row['octave'] = row['midi'] // 12 - 1
    out = Path('artifacts/note_inventory_20261028')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'inventory.csv').open('w', newline='') as stream:
        fields = ['pitch_class', 'octave', 'midi', 'source', 'track', 'string', 'fret', 'take',
                  'length_s', 'audible_s', 'attack_dbfs', 'pitch_error_cents', 'picks', 'file']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r['pitch_class'], r['midi'], r['source'], r['string'], r['fret'], r['take'])))
    summary = {'by_source_and_class': {}, 'positions': {}, 'levels': {}, 'take_levels_sustained': {}}
    for source in ('sustained_full', 'repick_clip', 'short_single'):
        for name in CLASSES.values():
            chosen = [r for r in rows if r['source'] == source and r['pitch_class'] == name]
            seconds = sum(max((r['audible_s'] or r['length_s']) - .3, 0) for r in chosen)
            positions = {(r['string'], r['fret']) for r in chosen}
            summary['by_source_and_class'][f'{source}:{name}'] = {
                'clips': len(chosen), 'distinct_string_fret_positions': len(positions),
                'octaves': sorted({r['octave'] for r in chosen}), 'strings': sorted({r['string'] for r in chosen}),
                'settled_seconds_after_300ms': round(seconds, 1),
                'median_clip_length_s': round(float(np.median([r['length_s'] for r in chosen])), 2) if chosen else None,
                'extra_repicks_not_counted': sum(r.get('picks', 1) - 1 for r in chosen) if source == 'repick_clip' else 0}
            summary['levels'][f'{source}:{name}'] = spread([r['attack_dbfs'] for r in chosen])
    for name in CLASSES.values():
        grouped = defaultdict(lambda: defaultdict(int))
        for row in rows:
            if row['pitch_class'] == name:
                grouped[f'{row["octave"]}|s{row["string"]}f{row["fret"]}'][row['source']] += 1
        summary['positions'][name] = {key: dict(value) for key, value in sorted(grouped.items())}
    sustained = [r for r in load() if r['source'] == 'sustained_full']
    for label, selection in [('all_72_positions', sustained),
                             ('a_c_d_positions', [r for r in sustained if r['midi'] % 12 in CLASSES]),
                             ('earlier_five_note_set', [r for r in sustained if r['string'] == 2 and r['fret'] <= 4])]:
        by_take = {take: [r['attack_dbfs'] for r in selection if r['take'] == take] for take in range(3)}
        summary['take_levels_sustained'][label] = {str(take): spread(values) for take, values in by_take.items()}
        keys = sorted({(r['string'], r['fret']) for r in selection})
        louder = 0
        for key in keys:
            levels = {r['take']: r['attack_dbfs'] for r in selection if (r['string'], r['fret']) == key}
            louder += int(levels[0] >= max(levels[1], levels[2]))
        summary['take_levels_sustained'][label]['positions_where_take0_is_loudest'] = f'{louder}/{len(keys)}'
    summary['totals'] = {}
    for name in CLASSES.values():
        chosen = [r for r in rows if r['pitch_class'] == name]
        summary['totals'][name] = {
            'clips': len(chosen), 'attacks': sum(r.get('picks', 1) for r in chosen),
            'distinct_string_fret_positions': len({(r['string'], r['fret']) for r in chosen}),
            'positions_with_only_short_clips': len({(r['string'], r['fret']) for r in chosen}
                - {(r['string'], r['fret']) for r in chosen if r['source'] != 'short_single'}),
            'octaves': sorted({r['octave'] for r in chosen})}
    summary['pitch_error_cents'] = {}
    for label, selection in [('sustained_take0', [r for r in rows if r['source'] == 'sustained_full' and r['take'] == 0]),
                             ('sustained_take1', [r for r in rows if r['source'] == 'sustained_full' and r['take'] == 1]),
                             ('sustained_take2', [r for r in rows if r['source'] == 'sustained_full' and r['take'] == 2]),
                             ('repick', [r for r in rows if r['source'] == 'repick_clip']),
                             ('short_single', [r for r in rows if r['source'] == 'short_single'])]:
        summary['pitch_error_cents'][label] = spread([r['pitch_error_cents'] for r in selection])
    suspicious = [r for r in rows if r['pitch_error_cents'] is not None and abs(r['pitch_error_cents']) > 35]
    summary['pitch_error_over_35_cents'] = [{'file': r['file'], 'midi': r['midi'], 'cents': r['pitch_error_cents']}
                                           for r in suspicious]
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in ('totals', 'pitch_error_cents')}, indent=1))
    print('PITCH_ERROR_OVER_35', json.dumps(summary['pitch_error_over_35_cents'], indent=1))
    for name in CLASSES.values():
        print(name, 'distinct clips by octave|position:', json.dumps(summary['positions'][name]))
    print('Saved', out.resolve())


if __name__ == '__main__':
    main()
