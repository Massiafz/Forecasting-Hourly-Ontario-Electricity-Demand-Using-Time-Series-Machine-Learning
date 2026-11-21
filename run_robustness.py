"""Validation-only reporting-outage and shorter-training-history experiments.
Run: venv/bin/python run_robustness.py
Existing source data and models are never overwritten; outputs: results/robustness/.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/robustness'
TARGET = 'Ontario Demand'
STAMP = 'TimestampUTC'
SEED = 42
PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=7,
              subsample=1.0, colsample_bytree=1.0, random_state=42,
              objective='reg:squarederror', n_jobs=-1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(actual, predicted):
    error = np.asarray(predicted, dtype=float) - actual
    assert np.isfinite(error).all()
    return dict(MAE_MW=float(abs(error).mean()), RMSE_MW=float(np.sqrt((error**2).mean())),
                MAPE_pct=float(100*abs(error/actual).mean()), Bias_MW=float(error.mean()))


def carry_forward(values, missing, prior):
    """Replace unavailable lag-1 arrivals with last received reading; no target access."""
    last, source = float(prior), -1
    used, ages = np.empty(len(values)), np.empty(len(values), dtype=int)
    for i, value in enumerate(values):
        if not missing[i] and np.isfinite(value):
            last, source = float(value), i
        used[i], ages[i] = last, i-source+1
    return used, ages


def main():
    started = datetime.now(timezone.utc).isoformat()
    # Covers first missing observation, consecutive losses, and recovery.
    used, ages = carry_forward(np.array([10, 20, 30, 40, 50]),
                               np.array([True, True, False, True, False]), 5)
    assert used.tolist() == [5, 5, 30, 30, 50] and ages.tolist() == [2, 3, 1, 2, 1]
    files = ['processed/train.csv', 'processed/validation.csv', 'results/baseline_table.csv', 'requirements.txt', 'ml_ready_demand_and_weather.csv']
    checksums = {f: sha(ROOT/f) for f in files}
    train, val = [pd.read_csv(ROOT/f'processed/{s}.csv', parse_dates=[STAMP]).set_index(STAMP)
                  for s in ('train', 'validation')]
    assert (len(train), len(val)) == (41577, 8910)
    assert list(train.columns) == list(val.columns)
    for frame in (train, val):
        assert frame.index.is_monotonic_increasing and not frame.index.has_duplicates
        assert np.isfinite(frame.to_numpy()).all() and (frame[TARGET] > 0).all()
    assert train.index.max() < val.index.min()
    assert (val.index[0]-train.index[-1]).total_seconds() == 3600
    gaps = val.index.to_series().diff().dropna().dt.total_seconds().ne(3600).sum()
    # Confirm the recent-demand stream really is past observed demand.
    assert val.DemandLag_1.iloc[0] == train[TARGET].iloc[-1]
    consecutive = val.index.to_series().diff().dt.total_seconds().to_numpy()[1:] == 3600
    assert np.array_equal(val.DemandLag_1.to_numpy()[1:][consecutive], val[TARGET].to_numpy()[:-1][consecutive])
    # Recover the actual hourly arrival stream, including hours excluded from model rows.
    # Read only timestamp/demand columns and retain pre-issue observations within validation.
    pieces = []
    for chunk in pd.read_csv(ROOT/'ml_ready_demand_and_weather.csv', usecols=[STAMP, TARGET], chunksize=100000):
        chunk[STAMP] = pd.to_datetime(chunk[STAMP], utc=True)
        pieces.append(chunk.loc[(chunk[STAMP] >= val.index[0]-pd.Timedelta(hours=2)) &
                                (chunk[STAMP] <= val.index[-1]-pd.Timedelta(hours=1))])
    raw = pd.concat(pieces)
    assert raw.groupby(STAMP)[TARGET].nunique().max() == 1
    demand = raw.drop_duplicates(STAMP).set_index(STAMP)[TARGET].sort_index()
    clock = pd.date_range(val.index[0], val.index[-1], freq='h')
    arrivals = demand.reindex(clock-pd.Timedelta(hours=1)).to_numpy()
    prior = float(demand.loc[val.index[0]-pd.Timedelta(hours=2)])
    positions = clock.get_indexer(val.index)
    assert (positions >= 0).all()
    assert np.array_equal(arrivals[positions], val.DemandLag_1.to_numpy())
    features = [c for c in train.columns if c != TARGET]
    assert len(features) == 31
    actual = val[TARGET].to_numpy(dtype=float)
    original_train, original_val = train.copy(deep=True), val.copy(deep=True)
    predictions = pd.DataFrame({STAMP: val.index, 'Actual_MW': actual})
    log, history, missing_rows = [], [], []
    full_models, clean_maes = {}, {}
    saved = pd.read_csv(ROOT/'results/baseline_table.csv')
    for fraction in (1.0, 0.5, 0.25):
        count = int(len(train)*fraction)
        subset = train.iloc[-count:]
        for name in ('XGBoost', 'Ridge'):
            run_id = f'H{len(history)+1:03}'
            model = XGBRegressor(**PARAMS) if name == 'XGBoost' else make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            start = time.perf_counter()
            if name == 'XGBoost':
                model.fit(subset[features], subset[TARGET], eval_set=[(val[features], val[TARGET])], verbose=False)
            else:
                model.fit(subset[features], subset[TARGET])
            seconds = time.perf_counter()-start
            pred = model.predict(val[features])
            metric = score(actual, pred)
            if fraction == 1.0:
                historical_name = 'XGB_Depth_7' if name == 'XGBoost' else 'Ridge'
                expected = float(saved.loc[(saved.Split == 'validation') & (saved.Model == historical_name), 'MAE_MW'].iloc[0])
                assert abs(metric['MAE_MW']-expected) < 0.001, 'Clean model reproduction failed'
                full_models[name], clean_maes[name] = model, metric['MAE_MW']
            row = dict(Run_ID=run_id, Model=name, Training_Fraction=fraction, Train_N=count,
                       Train_Start=str(subset.index[0]), Train_End=str(subset.index[-1]),
                       **metric, Delta_MAE_MW=metric['MAE_MW']-clean_maes[name],
                       Delta_MAE_pct=100*(metric['MAE_MW']/clean_maes[name]-1), N=len(val), Fit_Seconds=seconds)
            history.append(row)
            predictions[run_id] = pred
            log.append(dict(**row, experiment='recent contiguous training history',
                            completed_utc=datetime.now(timezone.utc).isoformat(),
                            parameters=PARAMS if name == 'XGBoost' else dict(alpha=1.0, scaler='training-subset StandardScaler'),
                            test_evaluated=False, features=features))
    # Nested masks: the 5% scenario is a subset of 10%, itself a subset of 20%.
    order = np.random.default_rng(SEED).permutation(len(val))
    mask_table = pd.DataFrame({STAMP: val.index, 'Original_DemandLag_1': val.DemandLag_1.to_numpy()})
    previous_mask = np.zeros(len(val), dtype=bool)
    for rate in (0.0, 0.05, 0.10, 0.20):
        count = int(np.floor(len(val)*rate+0.5))
        mask = np.zeros(len(val), dtype=bool)
        mask[order[:count]] = True
        assert np.all(~previous_mask | mask)
        previous_mask = mask.copy()
        hourly_mask = np.zeros(len(clock), dtype=bool)
        hourly_mask[positions] = mask
        all_used, all_ages = carry_forward(arrivals, hourly_mask, prior)
        used, ages = all_used[positions], all_ages[positions]
        assert np.array_equal(used[~mask], val.DemandLag_1.to_numpy()[~mask])
        assert (ages[~mask] == 1).all() and (ages[mask] >= 2).all()
        x = val[features].copy()
        x['DemandLag_1'] = used
        pd.testing.assert_frame_equal(x.drop(columns='DemandLag_1'), val[features].drop(columns='DemandLag_1'))
        label = f'{int(rate*100):02}'
        mask_table['Missing_'+label] = mask
        mask_table['Used_DemandLag_1_'+label] = used
        mask_table['Reading_Age_Hours_'+label] = ages
        preds = {name: model.predict(x) for name, model in full_models.items()}
        preds.update(Naive_previous_hour=used, Naive_previous_day=val.DemandLag_24.to_numpy(),
                     Naive_previous_week=val.DemandLag_168.to_numpy())
        for name, pred in preds.items():
            run_id = f'M{len(missing_rows)+1:03}'
            metric = score(actual, pred)
            if rate == 0:
                if name not in clean_maes:
                    clean_maes[name] = metric['MAE_MW']
                else:
                    assert np.isclose(metric['MAE_MW'], clean_maes[name])
            row = dict(Run_ID=run_id, Model=name, Missing_Rate=rate, Missing_Count=count,
                       Actual_Missing_pct=100*count/len(val), **metric,
                       Delta_MAE_MW=metric['MAE_MW']-clean_maes[name],
                       Delta_MAE_pct=100*(metric['MAE_MW']/clean_maes[name]-1),
                       Affected_Hours_MAE_MW=float(abs(np.asarray(pred)[mask]-actual[mask]).mean()) if count else None,
                       Max_Reading_Age_Hours=int(ages.max()), N=len(val))
            if name in ('Naive_previous_day', 'Naive_previous_week'):
                assert row['Delta_MAE_MW'] == 0
            missing_rows.append(row)
            predictions[run_id] = pred
            log.append(dict(**row, experiment='unavailable latest-demand arrivals', mask_seed=SEED,
                            fitted_model_run={'XGBoost':'H001','Ridge':'H002'}.get(name, 'no fit'),
                            retrained=False, test_evaluated=False,
                            completed_utc=datetime.now(timezone.utc).isoformat()))
    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(val, original_val)
    assert checksums == {f: sha(ROOT/f) for f in files}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(OUT/'training_history_metrics.csv', index=False)
    pd.DataFrame(missing_rows).to_csv(OUT/'missing_demand_metrics.csv', index=False)
    predictions.to_csv(OUT/'predictions_validation.csv', index=False)
    mask_table.to_csv(OUT/'missing_demand_inputs.csv', index=False)
    saved_predictions = pd.read_csv(OUT/'predictions_validation.csv')
    assert pd.to_datetime(saved_predictions[STAMP], utc=True).equals(pd.Series(val.index))
    for row in history+missing_rows:
        assert abs(score(actual, saved_predictions[row['Run_ID']])['MAE_MW']-row['MAE_MW']) < 0.0001
    with (OUT/'experiment_log.jsonl').open('w') as stream:
        for row in log:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    manifest = dict(started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
                    input_sha256=checksums, script_sha256=sha(Path(__file__)),
                    git_head=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                    platform=platform.platform(), logical_cpus=os.cpu_count(),
                    train_rows=len(train), validation_rows=len(val),
                    validation_start=str(val.index[0]), validation_end=str(val.index[-1]),
                    seed=SEED, xgb_parameters=PARAMS,
                    masks='One fixed-seed random permutation; nested masks with nearest-integer counts.',
                    missing_semantics='Latest-demand arrival unavailable at selected forecast times. Carry forward last received reading across consecutive losses. Historical 24/168-hour lags remain intact, assuming archival recovery before those ages. Not permanent deletion of observations.',
                    prior_reading='Hourly raw-demand stream, initialized at t0 minus 2 hours; missing raw observations also carry forward. Only selected validation issue times receive synthetic outages.',
                    validation_gap_transitions=int(gaps), hourly_clock_rows=len(clock),
                    prior_attempt='Pre-fit validation check found nonconsecutive rows. Implementation revised to use actual hourly arrival timeline before fitting.',
                    training_semantics='Most recent floor(fraction * train_rows) rows. Changes duration and seasonal coverage, not sample count alone. Lagged inputs at subset starts retain earlier observations.',
                    limitations='One training seed and one nested missingness pattern; synthetic stress levels, not measured reporting failure rates. Fixed hyperparameters, no retuning. Development evaluation; no uncertainty intervals for these robustness deltas.',
                    test_loaded=False, test_evaluated=False, original_inputs_unchanged=True,
                    checks='Baseline reproduction, carry-forward edge cases, nested masks, unaffected features, naive negative controls, input hashes and saved-prediction MAEs passed.',
                    output_policy='Replaces only results/robustness outputs; archive previous outputs before reruns if needed.')
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(pd.DataFrame(history)[['Run_ID','Model','Training_Fraction','Train_N','MAE_MW','Delta_MAE_MW']].to_string(index=False))
    print(pd.DataFrame(missing_rows)[['Run_ID','Model','Missing_Rate','Missing_Count','MAE_MW','Delta_MAE_MW']].to_string(index=False))
    print('All checks passed; test data untouched.')


if __name__ == '__main__':
    main()
