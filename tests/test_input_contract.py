import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from src.pipeline import load_data_safe, preprocess
from src.quality import check_quality_gates, validate_keys, validate_labels, check_target_columns


def inputs(tmp_path, features=None, labels=None):
    if features is None:
        features = pd.DataFrame({'subscriber_key': ['a', 'b'], 'balance': [1., -2.]})
    if labels is None:
        labels = pd.DataFrame({'subscriber_key': ['a', 'b'], 'churned': [0, 1]})
    f, y = tmp_path / 'features.parquet', tmp_path / 'truth.csv'
    features.to_parquet(f, index=False)
    labels.to_csv(y, index=False)
    return f, y


@pytest.mark.parametrize('bad', [0.9, 1.1, -0.5, 'invalid', np.nan, np.inf])
def test_invalid_raw_label(tmp_path, bad):
    f, y = inputs(tmp_path, labels=pd.DataFrame({'subscriber_key': ['a', 'b'], 'churned': [0, bad]}))
    with pytest.raises(ValueError, match='churned'):
        load_data_safe(f, y)


@pytest.mark.parametrize('side', ['features', 'labels'])
def test_duplicate_join_keys(tmp_path, side):
    kwargs = ({'features': pd.DataFrame({'subscriber_key': ['a', 'a'], 'balance': [1., 2.]})}
              if side == 'features' else {'labels': pd.DataFrame({'subscriber_key': ['a', 'a'], 'churned': [0, 1]})})
    with pytest.raises(ValueError, match='duplicate'):
        load_data_safe(*inputs(tmp_path, **kwargs))


@pytest.mark.parametrize('bad', [None, '', '  '])
def test_invalid_key_before_join(tmp_path, bad):
    f, y = inputs(tmp_path, features=pd.DataFrame({'subscriber_key': ['a', bad], 'balance': [1., 2.]}))
    with pytest.raises(ValueError, match='subscriber_key'):
        load_data_safe(f, y)


def test_missing_label_column(tmp_path):
    with pytest.raises(ValueError, match='churned'):
        load_data_safe(*inputs(tmp_path, labels=pd.DataFrame({'subscriber_key': ['a', 'b']})))


def test_missing_key_column(tmp_path):
    with pytest.raises(ValueError, match='subscriber_key'):
        load_data_safe(*inputs(tmp_path, features=pd.DataFrame({'balance': [1., 2.]})))


def test_empty_join(tmp_path):
    with pytest.raises(ValueError, match='No matching'):
        load_data_safe(*inputs(tmp_path, labels=pd.DataFrame({'subscriber_key': ['c', 'd'], 'churned': [0, 1]})))


def test_empty_data():
    with pytest.raises(ValueError, match='empty'):
        check_quality_gates(pd.DataFrame({'subscriber_key': [], 'churned': []}))


def test_direct_target_leakage(tmp_path):
    f, y = inputs(tmp_path, features=pd.DataFrame({'subscriber_key': ['a', 'b'], 'churned': [0, 1]}))
    with pytest.raises(ValueError, match='Target-like'):
        load_data_safe(f, y)


@pytest.mark.parametrize('value', [np.inf, -np.inf])
def test_infinite_feature(value):
    df = pd.DataFrame({'subscriber_key': ['a', 'b'], 'churned': [0, 1], 'balance': [1., value]})
    with pytest.raises(ValueError, match='Infinite'):
        check_quality_gates(df)


def test_train_only_scaler_and_nan_policy():
    df = pd.DataFrame({'subscriber_key': [f's{i}' for i in range(40)],
                       'churned': [0, 1] * 20, 'balance': np.arange(40, dtype=float)})
    df.loc[5, 'balance'] = np.nan
    train, temp = train_test_split(df, test_size=.4, random_state=42, stratify=df.churned)
    val, test = train_test_split(temp, test_size=.5, random_state=42, stratify=temp.churned)
    Xtr, Xv, Xt, _, _, _, cols, scaler = preprocess(df)
    assert cols == ['balance']
    assert np.isclose(scaler.mean_[0], train.balance.fillna(0).mean())
    assert scaler.n_samples_seen_ == len(train)
    for x, part in zip((Xtr, Xv, Xt), (train, val, test)):
        assert np.isfinite(x).all()
        np.testing.assert_allclose(scaler.inverse_transform(x).ravel(), part.balance.fillna(0), atol=1e-12)


def test_raw_contract_without_files():
    for bad in [0.9, 1.1, -0.5, 'invalid', np.nan, np.inf]:
        with pytest.raises(ValueError, match='churned'):
            validate_labels(pd.DataFrame({'churned': [0, bad]}))
    for bad in [None, '', '  ']:
        with pytest.raises(ValueError, match='subscriber_key'):
            validate_keys(pd.DataFrame({'subscriber_key': ['a', bad]}), 'input')
    with pytest.raises(ValueError, match='duplicate'):
        validate_keys(pd.DataFrame({'subscriber_key': ['a', 'a']}), 'input')
    with pytest.raises(ValueError, match='Target-like'):
        check_target_columns(pd.DataFrame({'churned': [0, 1]}))
    assert validate_labels(pd.DataFrame({'churned': [False, True]})).tolist() == [0, 1]


def test_exact_target_proxy_warns_on_train(caplog):
    df = pd.DataFrame({'subscriber_key': [f's{i}' for i in range(40)],
                       'churned': [0, 1] * 20, 'proxy': [0, 1] * 20})
    preprocess(df)
    assert 'Potential direct target proxy on train: proxy' in caplog.text
