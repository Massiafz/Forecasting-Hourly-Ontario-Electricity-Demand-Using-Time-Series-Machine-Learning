"""Render paper figures from saved results; no fitting or model selection.

Run: venv/bin/python plot_results_figures.py
"""
from pathlib import Path
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'ontario-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
OUT = RESULTS / 'figures'


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 200})
    ci = pd.read_csv(RESULTS / 'uncertainty/mae_confidence_intervals.csv')
    ci = ci[ci.mean_block_hours == 168].set_index('model', verify_integrity=True)
    baseline = pd.read_csv(RESULTS / 'baseline_table.csv')
    test = baseline[baseline.Split == 'test'].set_index('Model')
    models = ['Naive_previous_hour', 'Naive_previous_day', 'Naive_previous_week',
              'Ridge', 'XGB_Default', 'XGB_Depth_7']
    labels = ['Previous hour', 'Previous day', 'Previous week', 'Ridge',
              'XGBoost default', 'XGBoost depth 7 (selected)']
    data = ci.loc[models]
    np.testing.assert_allclose(data.observed_MAE_MW, test.loc[models, 'MAE_MW'], atol=1e-5, rtol=0)
    assert np.isfinite(data.to_numpy()).all()
    assert (data.CI95_lower_MW <= data.observed_MAE_MW).all()
    assert (data.CI95_upper_MW >= data.observed_MAE_MW).all()
    fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
    for i, (_, row) in enumerate(data.iterrows()):
        color = '#00786b' if i == 5 else '#345b82'
        ax.errorbar(row.observed_MAE_MW, i,
                    xerr=[[row.observed_MAE_MW-row.CI95_lower_MW],
                          [row.CI95_upper_MW-row.observed_MAE_MW]],
                    fmt='o', color=color, capsize=4, markersize=7, linewidth=1.8)
        ax.text(row.CI95_upper_MW+22, i, f'{row.observed_MAE_MW:.2f}', va='center', fontsize=10)
    ax.set(yticks=range(6), yticklabels=labels, xlabel='Test MAE (MW; lower is better)',
           xlim=(0, 1450), title='Test error with approximate 95% confidence intervals')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'main_results.{ext}')
    plt.close(fig)

    tuning = pd.read_csv(RESULTS / 'hyperparameter_experiment_results.csv').set_index('Experiment', verify_integrity=True)
    base = tuning.loc['XGB_Default']
    panels = [('n_estimators', 'Number of trees', ['XGB_Trees_50','XGB_Trees_100','XGB_Default','XGB_Trees_400']),
              ('learning_rate', 'Learning rate', ['XGB_LearningRate_001','XGB_Default','XGB_LearningRate_010']),
              ('max_depth', 'Maximum depth', ['XGB_Depth_3','XGB_Default','XGB_Depth_7'])]
    params = ['n_estimators','learning_rate','max_depth','subsample','colsample_bytree']
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharey=True, layout='constrained')
    for ax, (param, label, names) in zip(axes, panels):
        rows = tuning.loc[names].sort_values(param)
        for fixed in set(params)-{param}:
            assert (rows[fixed] == base[fixed]).all(), (param, fixed)
        assert (rows.N == 8910).all()
        ax.plot(rows[param], rows.MAE_MW, 'o-', color='#345b82', linewidth=1.8)
        ax.scatter([base[param]], [base.MAE_MW], marker='s', s=60, color='#d18a00', zorder=3, label='Default configuration')
        if param == 'max_depth':
            selected = rows.loc['XGB_Depth_7']
            ax.scatter([selected[param]], [selected.MAE_MW], marker='*', s=150, color='#00786b', zorder=4, label='Selected configuration')
        for _, r in rows.iterrows():
            ax.annotate(f'{r.MAE_MW:.2f}', (r[param], r.MAE_MW), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
        ax.set(xlabel=label, xticks=rows[param], ylim=(150, 430))
        ax.margins(x=.18)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Validation MAE (MW; lower is better)')
    axes[2].legend(loc='upper right', fontsize=8, frameon=False)
    fig.suptitle('XGBoost sensitivity: one parameter changed at a time')
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'hyperparameter_sensitivity.{ext}')
    plt.close(fig)
    print('Saved two figures as PNG and PDF; source metrics and fixed configurations verified.')


if __name__ == '__main__':
    main()
