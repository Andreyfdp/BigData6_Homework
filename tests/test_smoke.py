import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from mlflow.tracking import MlflowClient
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

    artifacts = tmp_path / 'artifacts'
    cols = json.loads((artifacts / 'features.json').read_text())
    assert cols == ['balance']
    model = joblib.load(artifacts / 'best_model.pkl')
    scaler = joblib.load(artifacts / 'scaler.pkl')
    assert model.n_features_in_ == scaler.n_features_in_ == len(cols)
    assert model.predict(scaler.transform(pd.DataFrame({'balance': [0.1]}))).shape == (1,)
    assert json.loads((artifacts / 'metrics.json').read_text()) == metrics
    client = MlflowClient(tracking_uri=f'sqlite:///{artifacts / "tracking" / "mlflow.db"}')
    experiment = client.get_experiment_by_name('churn_6.2')
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1 and runs[0].info.status == 'FINISHED'
    assert runs[0].data.metrics['test_auc'] == metrics['test_auc']
    assert runs[0].data.params['dataset'] == 'synthetic'
    assert {a.path for a in client.list_artifacts(runs[0].info.run_id, 'model')} == {
        'model/best_model.pkl', 'model/scaler.pkl', 'model/features.json', 'model/metrics.json'}
