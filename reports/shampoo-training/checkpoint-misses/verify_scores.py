"""Recompute the report's primary scores from the published per-update measurements."""
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / 'data'


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[column] for column in ('seed', 'scale', 'beta', 'rate'))


def crossing(values):
    return next((h for h, value in enumerate(values) if value > 1), 65)


def verify_quartic():
    with gzip.open(DATA / 'quartic-updates.csv.gz', 'rt') as stream:
        paths = defaultdict(list)
        for row in csv.DictReader(stream):
            paths[key(row)].append(row)
    endpoints = {key(row): row for row in read('quartic-drift.csv')}
    original_audit = {key(row): row for row in read('quartic-first-error-replacement.csv')}
    assert paths.keys() == endpoints.keys() == original_audit.keys() and len(paths) == 399
    for method, column in [('original', 'predicted_pct'), ('corrected', 'corrected_pct')]:
        positives = false_alarms = missed = timed_later = 0
        errors = []
        for ident, rows in paths.items():
            assert [int(r['update']) for r in rows] == list(range(65))
            measured = [float(r['measured_pct']) for r in rows]
            prediction = [float(r[column]) for r in rows]
            t, p = crossing(measured), crossing(prediction)
            previous = original_audit[ident]
            assert t == int(previous['actual_time']) and p == int(previous[f'{method}_time'])
            mae = mean(abs(x-y) for x, y in zip(measured[1:], prediction[1:]))
            assert math.isclose(mae, float(previous[f'{method}_mae']), abs_tol=1e-10)
            errors.append(mae)
            positives += t <= 64 and p <= 64
            false_alarms += t == 65 and p <= 64
            missed += t <= 64 and p == 65
            timed_later += 1 < t <= 64 and p <= 64 and abs(t-p) <= 4
        assert (positives, false_alarms, missed, timed_later) == (128,244,0,0)
        print(f'{method}: {positives} detected, {false_alarms} false alarms, '
              f'{timed_later}/93 later crossings within four updates, mean absolute error {mean(errors):.3f} pp')
    assert sum(int(r['actual_time']) == 1 for r in endpoints.values()) == 35
    assert all((int(r['original_time']) <= 64) == (int(r['corrected_time']) <= 64) for r in endpoints.values())
    ratios = [float(r['observed_over_assumed']) for r in endpoints.values()]
    cosines = [float(r['drift_cosine']) for r in endpoints.values()]
    assert sum(x < 1 for x in ratios) == 366 and sum(x < 0 for x in cosines) == 265
    print(f'Net change divided by assumed change, median {median(ratios):.3f}. '
          f'Direction cosine, median {median(cosines):.3f}.')


def verify_nonlinear():
    cases = read('conditions.csv')
    measurements = read('predictions.csv')
    assert len(cases) == 132 and sum(r['admitted']=='True' for r in cases) == 103
    assert len(measurements) == 103*6
    expected = {(r['group'],r['method']):r for r in read('summary.csv')}
    for group in ('from_init','edge_contact'):
        for method in ('velocity','fixed','live','blind'):
            rows = [r for r in measurements if r['method']==method and
                    (r['kind']=='from_init' if group=='from_init' else int(r['active_substeps'])>0)]
            true = [float(r['measured_distance']) for r in rows]
            pred = [float(r['predicted_distance']) for r in rows]
            score = 100*median(abs(p-x)/x for p,x in zip(pred,true))
            mae = mean(100*abs(p-x)/float(r['initial_weight_norm']) for p,x,r in zip(pred,true,rows))
            match = expected[group,method]
            assert math.isclose(score,float(match['median_relative_percent']),abs_tol=1e-9)
            assert math.isclose(mae,float(match['mean_error_pp']),abs_tol=1e-12)
            print(f'{group}, {method}: n={len(rows)}, median relative error {score:.3f}%')


if __name__ == '__main__':
    verify_quartic()
    verify_nonlinear()
