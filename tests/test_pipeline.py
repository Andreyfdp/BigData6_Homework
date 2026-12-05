import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.pipeline import preprocess, save_artifacts, load_data_safe
from pathlib import Path


def test_preprocess_negative_values():
    df = pd.DataFrame({'subscriber_key': [str(i) for i in range(20)],
                       'churned': [0, 1] * 10,
                       'balance': np.arange(-10, 10, dtype=float)})
    X_train, X_val, X_test, y_train, y_val, y_test, cols, scaler = preprocess(df)
    assert cols == ['balance']
    assert [len(X_train), len(X_val), len(X_test)] == [12, 4, 4]
    assert np.isfinite(X_train).all()
    assert np.isclose(X_train.mean(), 0)
    assert (scaler.inverse_transform(X_train) < 0).any()


def test_save_artifacts_idempotent(tmp_path):
    config = {'artifacts': {'model_dir': str(tmp_path),
              'model_name': 'best_model.pkl', 'scaler_name': 'scaler.pkl',
              'features_name': 'features.json', 'metrics_name': 'metrics.json'}}
    scaler = StandardScaler().fit([[0], [1]])
    save_artifacts({'version': 1}, scaler, ['balance'], {'test_auc': 0.8}, config)
    save_artifacts({'version': 2}, scaler, ['balance'], {'test_auc': 0.9}, config)
    assert {p.name for p in tmp_path.iterdir()} == {'best_model.pkl', 'scaler.pkl', 'features.json', 'metrics.json'}
    assert joblib.load(tmp_path / 'best_model.pkl') == {'version': 2}
    assert json.loads((tmp_path / 'metrics.json').read_text())['test_auc'] == 0.9


def test_data_schema(tmp_path):
    df = pd.DataFrame({'subscriber_key': ['a', 'b'], 'balance': [1.0, -2.0]})
    features = tmp_path / 'features.parquet'
    labels = tmp_path / 'churn_truth.csv'
    df.to_parquet(features, index=False)
    pd.DataFrame({'subscriber_key': ['a', 'b'], 'churned': [0, 1]}).to_csv(labels, index=False)
    merged = load_data_safe(features, labels)
    assert len(merged) == 2
    assert {'subscriber_key', 'churned'} <= set(merged.columns)
    assert merged['churned'].isin([0, 1]).all()


def test_missing_data(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        load_data_safe(tmp_path / 'missing.parquet', tmp_path / 'missing.csv')
