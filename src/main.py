import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

from src.pipeline import load_data_safe, preprocess, train_model, evaluate, save_artifacts
from src.quality import check_quality_gates
from src.retry import retry
from src.database import publish_metrics


def file_md5(path):
    digest = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_pipeline_62(config_path='config.json'):
    import mlflow
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    target = Path(cfg['artifacts']['model_dir']).resolve()
    target.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format=cfg['logging']['format'],
        handlers=[logging.FileHandler(target / 'pipeline.log', encoding='utf-8'), logging.StreamHandler()], force=True)
    tracking = target / 'tracking'
    tracking.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f'sqlite:///{tracking / "mlflow.db"}')
    if mlflow.get_experiment_by_name('churn_6.2') is None:
        mlflow.create_experiment('churn_6.2', artifact_location=(tracking / 'mlruns').as_uri())
    mlflow.set_experiment('churn_6.2')
    dataset = os.getenv('DATASET_LABEL', cfg.get('dataset', 'original'))
    with mlflow.start_run(run_name='rf_baseline') as run:
        paths = cfg['data']
        df = retry()(load_data_safe)(paths['features_path'], paths['churn_path'])
        check_quality_gates(df)
        split = cfg['preprocessing']
        X_train, X_val, X_test, y_train, y_val, y_test, cols, scaler = preprocess(
            df, split['random_state'], split['test_size'], split['val_size'])
        model, seconds = train_model(X_train, y_train, cfg['model'])
        metrics = {k: float(v) for k,v in evaluate(model, X_val, y_val, X_test, y_test).items()}
        metrics.update(train_time_sec=float(seconds), n_features=len(cols), n_rows=len(df))
        save_artifacts(model, scaler, cols, metrics, cfg)
        mlflow.log_params(cfg['model'])
        mlflow.log_params({'seed': split['random_state'], 'dataset': dataset,
                           'features_md5': file_md5(paths['features_path']),
                           'churn_md5': file_md5(paths['churn_path'])})
        mlflow.log_metrics({**metrics, 'test_roc_auc': metrics['test_auc']})
        for key in ('model_name','scaler_name','features_name','metrics_name'):
            mlflow.log_artifact(str(target / cfg['artifacts'][key]), artifact_path='model')
        mlflow.log_artifact(str(config_path), artifact_path='configuration')
        publish_metrics(run.info.run_id, metrics, dataset)
        logging.info('Pipeline complete: %s', metrics)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    args = parser.parse_args()
    print(json.dumps(run_pipeline_62(args.config), indent=2))
