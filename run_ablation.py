"""Fixed-configuration feature ablations on saved train/validation splits.

Run from the repository: venv/bin/python run_ablation.py
Writes only results/ablation/. Never loads or evaluates the test split.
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
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'ablation'
TARGET = 'Ontario Demand'
TIMESTAMP = 'TimestampUTC'
PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=7,
              subsample=1.0, colsample_bytree=1.0, random_state=42,
              objective='reg:squarederror', n_jobs=-1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(actual, predicted):
    error = np.asarray(predicted, dtype=float) - actual
    assert np.isfinite(error).all()
    return dict(MAE_MW=float(np.abs(error).mean()),
                RMSE_MW=float(np.sqrt(np.square(error).mean())),
                MAPE_pct=float(100*np.abs(error/actual).mean()),
                Bias_MW=float(error.mean()))


def main():
    started = datetime.now(timezone.utc).isoformat()
    paths = [ROOT/'processed/train.csv', ROOT/'processed/validation.csv',
             ROOT/'results/hyperparameter_experiment_results.csv', ROOT/'requirements.txt']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    frames = {}
    for split in ('train', 'validation'):
        frame = pd.read_csv(ROOT/'processed'/f'{split}.csv')
        dates = pd.to_datetime(frame.pop(TIMESTAMP), utc=True)
        assert dates.is_monotonic_increasing and not dates.duplicated().any()
        assert not frame.isna().any().any() and np.isfinite(frame.to_numpy()).all()
        assert (frame[TARGET] > 0).all()
        frame.index = pd.DatetimeIndex(dates)
        frames[split] = frame
    train, val = frames['train'], frames['validation']
    assert list(train.columns) == list(val.columns)
    assert train.index.max() < val.index.min()
    assert (len(train), len(val)) == (41577, 8910)
    features = [c for c in train if c != TARGET]
    weather = [c for c in features if c.startswith(('Temperature_C_', 'Humidity_Pct_'))]
    calendar = ['HourOfDay', 'DayOfWeek', 'Month', 'IsWeekend']
    assert len(features) == 31 and len(weather) == 24
    assert set(calendar).issubset(features) and 'DemandLag_168' in features
    variants = {'Full': [], 'No_weekly_lag': ['DemandLag_168'],
                'No_weather': weather, 'No_calendar': calendar}
    historical = pd.read_csv(ROOT/'results/hyperparameter_experiment_results.csv')
    selected = historical.loc[historical.Experiment == 'XGB_Depth_7']
    assert len(selected) == 1
    for name in ('n_estimators', 'learning_rate', 'max_depth', 'subsample', 'colsample_bytree'):
        assert np.isclose(float(selected.iloc[0][name]), PARAMS[name])
    reference = float(selected.iloc[0]['MAE_MW'])
    actual = val[TARGET].to_numpy(dtype=float)
    predictions = pd.DataFrame({TIMESTAMP: val.index, 'Actual_MW': actual})
    rows, logs = [], []
    full_mae = None
    for i, (variant, removed) in enumerate(variants.items(), 1):
        kept = [c for c in features if c not in removed]
        model = XGBRegressor(**PARAMS)
        start = time.perf_counter()
        model.fit(train[kept], train[TARGET], eval_set=[(val[kept], val[TARGET])], verbose=False)
        elapsed = time.perf_counter()-start
        predicted = model.predict(val[kept])
        score = metrics(actual, predicted)
        if variant == 'Full':
            full_mae = score['MAE_MW']
            assert abs(full_mae-reference) <= 0.001, (
                f'Full model failed reproduction: {full_mae} versus {reference}. '
                'Investigate before interpreting ablations.')
        run_id = f'A{i:03}'
        rows.append(dict(Run_ID=run_id, Variant=variant, Feature_Count=len(kept),
                         **score, Delta_MAE_vs_Full_MW=score['MAE_MW']-full_mae,
                         Delta_MAE_vs_Full_pct=100*(score['MAE_MW']-full_mae)/full_mae,
                         N=len(val), Fit_Seconds=elapsed))
        logs.append(dict(run_id=run_id, variant=variant,
                         completed_utc=datetime.now(timezone.utc).isoformat(),
                         removed_features=removed, retained_features=kept,
                         explicit_hyperparameters=PARAMS, resolved_model_parameters={k: ('NaN' if isinstance(v, float) and np.isnan(v) else v)
                                                    for k, v in model.get_params().items()},
                         metrics=score, fit_seconds=elapsed, train_rows=len(train), validation_rows=len(val),
                         seed=42, early_stopping=False, test_evaluated=False,
                         observation='Fixed hyperparameters; positive delta means worse validation MAE.'))
        predictions[f'Predicted_{variant}'] = predicted
        print(f'{variant}: MAE={score["MAE_MW"]:.6f}, delta={score["MAE_MW"]-full_mae:+.6f} MW')
    assert hashes == {str(p.relative_to(ROOT)): digest(p) for p in paths}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv', index=False)
    predictions.to_csv(OUT/'predictions_validation.csv', index=False)
    # Reload the written forecasts to verify alignment and numerical agreement.
    reread = pd.read_csv(OUT/'predictions_validation.csv')
    assert len(reread) == len(val) and pd.to_datetime(reread[TIMESTAMP], utc=True).equals(pd.Series(val.index))
    for row in rows:
        check = metrics(actual, reread['Predicted_'+row['Variant']].to_numpy())
        assert abs(check['MAE_MW']-row['MAE_MW']) < 0.0001
    with (OUT/'experiment_log.jsonl').open('w') as stream:
        for record in logs:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    manifest = dict(started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
                    python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                    xgboost=xgboost.__version__, sklearn=sklearn.__version__,
                    platform=platform.platform(), logical_cpus=os.cpu_count(), git_head=git,
                    script_sha256=digest(Path(__file__)), input_sha256=hashes,
                    train_start=str(train.index.min()), train_end=str(train.index.max()),
                    validation_start=str(val.index.min()), validation_end=str(val.index.max()),
                    saved_full_validation_MAE_MW=reference, reproduced_full_validation_MAE_MW=full_mae,
                    reproduction_tolerance_MW=0.001, hyperparameters=PARAMS,
                    design='One feature-group removal per variant; fixed hyperparameters and identical rows.',
                    training_seeds=[42], test_evaluated=False, original_inputs_unchanged=True,
                    interpretation='Development-set diagnostic, not independent final evaluation or causal attribution.',
                    parameter_encoding='NaN string represents the XGBoost missing-value sentinel.',
                    prior_attempt='Fits completed; JSON export rejected the default NaN missing-value sentinel. Serialization fixed and all fits rerun.',
                    output_policy='Reruns replace only files in results/ablation; archive a run before repeating if needed.')
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Reproduction, alignment, saved-prediction and unchanged-input checks passed.')


if __name__ == '__main__':
    main()
