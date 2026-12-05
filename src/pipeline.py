import os, time, json, joblib, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score

def load_data_safe(data_path, churn_path):
    """Безопасная загрузка с обработкой ошибок."""
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Файл не найден: {data_path}")
        if not os.path.exists(churn_path):
            raise FileNotFoundError(f"Файл не найден: {churn_path}")

        df_feat = pd.read_parquet(data_path)
        df_churn = pd.read_csv(churn_path)
        df_churn['churned'] = df_churn['churned'].astype(int)

        df_model = df_feat.merge(
            df_churn[['subscriber_key', 'churned']],
            on='subscriber_key', how='inner'
        )
        logging.info(f"Данные загружены: {len(df_model):,} записей")
        return df_model
    except Exception as e:
        logging.error(f"Ошибка загрузки: {e}")
        raise

def preprocess(df_model, seed=42, test_size=0.4, val_size=0.5):
    """Разделение и масштабирование."""
    df_train, df_temp = train_test_split(
        df_model, test_size=test_size, random_state=seed, stratify=df_model['churned']
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=val_size, random_state=seed, stratify=df_temp['churned']
    )

    exclude_cols = [
        'subscriber_key', 'churned', 'last_call_dt', 'first_call', 'last_call',
        'main_node', 'node_id', 'main_category', 'main_channel', 'main_service', 'main_tariff'
    ]
    feature_cols = [c for c in df_train.columns if c not in exclude_cols]
    feature_cols = df_train[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    for df in [df_train, df_val, df_test]:
        df[feature_cols] = df[feature_cols].fillna(0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[feature_cols])
    X_val = scaler.transform(df_val[feature_cols])
    X_test = scaler.transform(df_test[feature_cols])

    return X_train, X_val, X_test, df_train['churned'].values, df_val['churned'].values, df_test['churned'].values, feature_cols, scaler

def train_model(X_train, y_train, params):
    """Обучение модели."""
    model = RandomForestClassifier(
        n_estimators=params.get('n_estimators', 100),
        max_depth=params.get('max_depth', 10),
        min_samples_split=params.get('min_samples_split', 10),
        min_samples_leaf=params.get('min_samples_leaf', 5),
        random_state=params.get('random_state', 42),
        class_weight=params.get('class_weight', 'balanced'),
        n_jobs=-1
    )
    start = time.time()
    model.fit(X_train, y_train)
    return model, time.time() - start

def evaluate(model, X_val, y_val, X_test, y_test):
    """Оценка модели."""
    return {
        'val_auc': roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]),
        'test_auc': roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        'test_f1': f1_score(y_test, model.predict(X_test)),
    }

def save_artifacts(model, scaler, feature_cols, metrics, config):
    """Идемпотентное сохранение артефактов."""
    model_dir = config['artifacts']['model_dir']
    os.makedirs(model_dir, exist_ok=True)

    from pathlib import Path
    from tempfile import TemporaryDirectory
    target = Path(model_dir)
    names = config['artifacts']
    with TemporaryDirectory(dir=target) as tmp:
        staging = Path(tmp)
        joblib.dump(model, staging / names['model_name'])
        joblib.dump(scaler, staging / names['scaler_name'])
        (staging / names['features_name']).write_text(json.dumps(feature_cols), encoding='utf-8')
        (staging / names['metrics_name']).write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        for path in staging.iterdir():
            os.replace(path, target / path.name)
    logging.info('Artifacts saved: %s', model_dir)

