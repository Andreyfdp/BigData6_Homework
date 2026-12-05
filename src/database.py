import os
from src.retry import retry


def publish_metrics(run_id, metrics, dataset):
    dsn = os.getenv('DATABASE_URL')
    if not dsn:
        return
    import psycopg

    @retry(exceptions=(psycopg.OperationalError,))
    def publish():
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("""CREATE TABLE IF NOT EXISTS model_runs (
                    run_id TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    dataset TEXT NOT NULL, n_rows INTEGER NOT NULL, n_features INTEGER NOT NULL,
                    val_auc DOUBLE PRECISION NOT NULL, test_auc DOUBLE PRECISION NOT NULL,
                    test_f1 DOUBLE PRECISION NOT NULL, train_time_sec DOUBLE PRECISION NOT NULL
                )""")
                cur.execute("""INSERT INTO model_runs
                    (run_id, dataset, n_rows, n_features, val_auc, test_auc, test_f1, train_time_sec)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_id) DO NOTHING""",
                    (run_id, dataset, metrics['n_rows'], metrics['n_features'], metrics['val_auc'],
                     metrics['test_auc'], metrics['test_f1'], metrics['train_time_sec']))
    publish()
