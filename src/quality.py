import logging
import numpy as np
import pandas as pd


NON_NEGATIVE = {'total_duration', 'total_bytes', 'total_calls', 'ticket_count',
                'unique_nodes', 'days_since_last_call'}
# Known direct target aliases; temporal/semantic leakage needs a separate audit.
TARGET_COLUMNS = {'churned', 'churned_x', 'churned_y', 'churn_truth',
                  'is_churned', 'target', 'label'}


def validate_keys(df, source):
    if 'subscriber_key' not in df:
        raise ValueError(f'{source}: missing subscriber_key')
    if df.empty:
        raise ValueError(f'{source}: empty dataset')
    key = df['subscriber_key']
    if key.isna().any() or not key.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f'{source}: null, non-string or blank subscriber_key')
    if key.duplicated().any():
        raise ValueError(f'{source}: duplicate subscriber_key')


def validate_labels(df):
    if 'churned' not in df:
        raise ValueError('Missing churned column')
    # Validate before integer conversion: 0.9 must not silently become 0.
    raw = pd.to_numeric(df['churned'], errors='coerce')
    if raw.isna().any() or not raw.isin([0, 1]).all():
        raise ValueError('churned must contain only 0 or 1')
    return raw.astype(int)


def check_target_columns(df):
    bad = TARGET_COLUMNS.intersection(str(c).strip().lower() for c in df.columns)
    if bad:
        raise ValueError(f'Target-like feature columns: {sorted(bad)}')


def check_numeric_features(df):
    numeric = df.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError('Infinite numeric values')


def build_schema_for(df):
    import pandera.pandas as pa

    columns = {'subscriber_key': pa.Column(str, nullable=False, unique=True),
               'churned': pa.Column(int, pa.Check.isin([0, 1]), nullable=False)}
    for col in df.columns:
        if col not in columns:
            columns[col] = pa.Column(checks=pa.Check.ge(0) if col in NON_NEGATIVE else None,
                                     nullable=True)
    return pa.DataFrameSchema(columns)


def check_quality_gates(df):
    validate_keys(df, 'model')
    validate_labels(df)
    check_target_columns(df.drop(columns=['churned']))
    check_numeric_features(df)
    build_schema_for(df).validate(df, lazy=True)
    logging.info('Quality gates passed')
