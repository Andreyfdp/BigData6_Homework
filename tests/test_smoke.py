import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.main import run_pipeline_62


def test_full_pipeline(tmp_path, monkeypatch):
    monkeypatch.delenv('DATABASE_URL', raising=False)
    monkeypatch.setenv('DATASET_LABEL', 'synthetic')
    rng = np.random.default_rng(42)
    keys = [f's{i}' for i in range(120)]
    labels = np.tile([0,1], 60)
    features = tmp_path / 'features.parquet'
    truth = tmp_path / 'churn_truth.csv'
    pd.DataFrame({'subscriber_key': keys, 'balance': labels + rng.normal(0,0.3,120)}).to_parquet(features, index=False)
    pd.DataFrame({'subscriber_key': keys, 'churned': labels}).to_csv(truth, index=False)
    cfg = json.loads((Path(__file__).parents[1] / 'config.json').read_text())
    cfg['data'] = {'features_path': str(features), 'churn_path': str(truth)}
    cfg['artifacts']['model_dir'] = str(tmp_path / 'artifacts')
    cfg['model']['n_estimators'] = 5
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))
    metrics = run_pipeline_62(config)
    assert metrics['n_rows'] == 120
    assert 0 <= metrics['test_auc'] <= 1
    assert all((tmp_path / 'artifacts' / cfg['artifacts'][key]).is_file() for key in ('model_name','scaler_name','features_name','metrics_name'))
    assert (tmp_path / 'artifacts' / 'tracking' / 'mlflow.db').is_file()
