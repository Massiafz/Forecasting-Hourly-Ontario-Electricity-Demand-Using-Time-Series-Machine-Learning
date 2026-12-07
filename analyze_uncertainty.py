"""Reproduce paired stationary-bootstrap intervals from existing saved prediction CSVs.

Run: python3 analyze_uncertainty.py
Requires Python >=3.9 and NumPy >=1.22. No training or network access.
Reads results/*.csv and writes only results/uncertainty/.
"""
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
INPUT = REPO / 'results'
ROOT = INPUT / 'uncertainty'
INPUT_FILES = {name: INPUT / name for name in (
    'predictions_test.csv', 'baseline_table.csv',
    'final_model_test_results.csv', 'hyperparameter_experiment_results.csv',
)}
INPUT_FILES.update({name: REPO / name for name in ('setup_and_train_model.py', 'requirements.txt')})
REPETITIONS = 2000
SEED = 42
BLOCK_LENGTHS = (24, 168)
SELECTED = 'XGB_Depth_7'
BASELINES = ('Naive_previous_hour', 'Ridge')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (ROOT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stationary_indices(rng, n, mean_length):
    # Restart uniformly with probability 1/L; otherwise advance one row,
    # wrapping the final observation to the first (circular continuation).
    positions = np.arange(n)
    restart = rng.random(n) < 1.0 / mean_length
    restart[0] = True
    starts = rng.integers(0, n, size=n)
    last_restart = np.maximum.accumulate(np.where(restart, positions, 0))
    indices = (starts[last_restart] + positions - last_restart) % n
    return indices


def main():
    input_hashes = {name: sha256(path) for name, path in INPUT_FILES.items()}
    rows = read_csv(INPUT / 'predictions_test.csv')
    dates = [datetime.fromisoformat(r['TimestampUTC']) for r in rows]
    assert len(rows) == 8910, 'Unexpected number of evaluation hours'
    assert all(t.utcoffset() is not None and t.utcoffset().total_seconds() == 0 for t in dates)
    assert len(set(dates)) == len(dates), 'Duplicate timestamp'
    assert all((b-a).total_seconds() == 3600 for a, b in zip(dates, dates[1:])), 'Gapped or unordered series'
    models = [k.removeprefix('Predicted_') for k in rows[0] if k.startswith('Predicted_')]
    actual = np.array([float(r['Actual_MW']) for r in rows])
    predictions = np.array([[float(r['Predicted_'+m]) for m in models] for r in rows])
    assert np.isfinite(actual).all() and np.isfinite(predictions).all()
    assert (actual > 0).all()
    errors = np.abs(actual[:, None] - predictions)
    observed = errors.mean(axis=0)
    saved = {r['Model']: r for r in read_csv(INPUT / 'baseline_table.csv') if r['Split'] == 'test'}
    final = read_csv(INPUT / 'final_model_test_results.csv')
    assert len(final) == 1 and final[0]['Model'] == SELECTED
    verification = []
    for j, model in enumerate(models):
        difference = observed[j] - float(saved[model]['MAE_MW'])
        assert abs(difference) < 0.00001, f'Saved MAE mismatch for {model}'
        assert int(saved[model]['N']) == len(rows)
        verification.append(dict(model=model, recomputed_MAE_MW=observed[j],
                                 saved_MAE_MW=saved[model]['MAE_MW'], difference_MW=difference,
                                 tolerance_MW=0.00001, passed=True))
    ROOT.mkdir(parents=True, exist_ok=True)
    write_csv('metric_verification.csv', verification)

    # Compact dependence diagnostics for interpretation, not model selection.
    series = {m: errors[:, models.index(m)] for m in (*BASELINES, SELECTED)}
    series.update({b+' minus '+SELECTED: errors[:, models.index(b)]-errors[:, models.index(SELECTED)] for b in BASELINES})
    acf = []
    for name, values in series.items():
        centered = values - values.mean()
        for lag in (1, 6, 24, 48, 168, 336):
            acf.append(dict(series=name, lag_hours=lag,
                            autocorrelation=np.dot(centered[:-lag], centered[lag:])/np.dot(centered, centered)))
    write_csv('dependence_diagnostics.csv', acf)

    summaries, comparisons, run_log = [], [], []
    sel = models.index(SELECTED)
    for block in BLOCK_LENGTHS:
        # Same seed reset for each separately documented block-length analysis.
        rng = np.random.default_rng(SEED)
        replicate_maes = np.empty((REPETITIONS, len(models)))
        first_indices = None
        for repetition in range(REPETITIONS):
            indices = stationary_indices(rng, len(rows), block)
            assert indices.shape == (len(rows),) and indices.min() >= 0 and indices.max() < len(rows)
            if repetition == 0:
                first_indices = indices.copy()
            # One index vector applied to the entire model matrix: paired sampling.
            replicate_maes[repetition] = errors[indices].mean(axis=0)
        # Verify seed reproducibility and paired-difference arithmetic independently.
        assert np.array_equal(first_indices, stationary_indices(np.random.default_rng(SEED), len(rows), block))
        for baseline in BASELINES:
            j = models.index(baseline)
            assert np.isclose((errors[first_indices, j]-errors[first_indices, sel]).mean(),
                              replicate_maes[0, j]-replicate_maes[0, sel], atol=1e-9)
        replicate_rows = []
        for r in range(REPETITIONS):
            record = dict(repetition=r+1, mean_block_hours=block)
            record.update({m+'_MAE_MW': replicate_maes[r, j] for j, m in enumerate(models)})
            record.update({'improvement_over_'+b+'_MW': replicate_maes[r, models.index(b)]-replicate_maes[r, sel] for b in BASELINES})
            replicate_rows.append(record)
        write_csv(f'bootstrap_replicates_{block}h.csv', replicate_rows)
        for j, model in enumerate(models):
            lo, hi = np.quantile(replicate_maes[:, j], [0.025, 0.975], method='linear')
            summaries.append(dict(model=model, mean_block_hours=block, observed_MAE_MW=observed[j],
                                  CI95_lower_MW=lo, CI95_upper_MW=hi, bootstrap_SD_MW=replicate_maes[:, j].std(ddof=1)))
        for baseline in BASELINES:
            j = models.index(baseline)
            differences = replicate_maes[:, j] - replicate_maes[:, sel]
            lo, hi = np.quantile(differences, [0.025, 0.975], method='linear')
            comparisons.append(dict(selected_model=SELECTED, baseline=baseline, mean_block_hours=block,
                                    observed_improvement_MW=observed[j]-observed[sel],
                                    observed_improvement_pct=100*(observed[j]-observed[sel])/observed[j],
                                    CI95_lower_MW=lo, CI95_upper_MW=hi, interval_above_zero=bool(lo > 0)))
        run_log.append(dict(analysis_id=f'U{block:03}', method='paired stationary bootstrap',
                            seed=SEED, mean_block_hours=block, repetitions=REPETITIONS,
                            observations=len(rows), models=len(models), fitting_performed=False,
                            observation='Fixed selected configuration; retrospective test-period uncertainty, not selection.'))
    write_csv('mae_confidence_intervals.csv', summaries)
    write_csv('paired_improvements.csv', comparisons)
    write_csv('analysis_log.csv', run_log)
    assert input_hashes == {name: sha256(path) for name, path in INPUT_FILES.items()}, 'Source inputs changed during analysis'
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                    numpy=np.__version__, platform=platform.platform(), seed=SEED, repetitions=REPETITIONS,
                    mean_block_hours=BLOCK_LENGTHS, selected_model=SELECTED, rows=len(rows),
                    start_utc=dates[0].isoformat(), end_utc=dates[-1].isoformat(), gaps=0,
                    checksum_algorithm='sha256', input_checksums=input_hashes,
                    script_sha256=sha256(Path(__file__)), confidence_method='pointwise percentile, linear quantiles',
                    circular_boundary=True, training_randomness_assessed=False,
                    bootstrap_SD_note='Resampling variability, NOT standard deviation across model-training seeds.')
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(comparisons, indent=2))
    print('Validation passed; source inputs unchanged; results saved to results/uncertainty/.')


if __name__ == '__main__':
    main()
