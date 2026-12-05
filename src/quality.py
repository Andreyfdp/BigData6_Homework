import pandera.pandas as pa

def build_schema_for(df):
    non_negative = {'total_duration', 'total_bytes', 'total_calls', 'ticket_count',
                    'unique_nodes', 'days_since_last_call'}
    columns = {'subscriber_key': pa.Column(str, nullable=False),
               'churned': pa.Column(int, pa.Check.isin([0, 1]), nullable=False)}
    for col in df.columns:
        if col not in columns:
            columns[col] = pa.Column(checks=pa.Check.ge(0) if col in non_negative else None,
                                     nullable=True)
    return pa.DataFrameSchema(columns)

def check_quality_gates(df, max_null_ratio=0.05):
    try:
        build_schema_for(df).validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        print(e.failure_cases)
        raise
    if df.empty:
        raise ValueError('Пустой набор данных')
    if (df[['subscriber_key', 'churned']].isna().mean() > max_null_ratio).any():
        raise ValueError('Превышена допустимая доля пропусков')
    print('Quality gates пройдены')
