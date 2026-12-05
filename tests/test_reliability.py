import pandas as pd
import pytest
from src.quality import check_quality_gates
from src.retry import retry
import pandera.pandas as pa


def test_quality_valid():
    check_quality_gates(pd.DataFrame({'subscriber_key':['a','b'], 'churned':[0,1], 'total_duration':[10,20]}))


@pytest.mark.parametrize('bad', [
    {'subscriber_key':['a',None], 'churned':[0,1], 'total_duration':[10,20]},
    {'subscriber_key':['a','b'], 'churned':[0,2], 'total_duration':[10,20]},
    {'subscriber_key':['a','b'], 'churned':[0,1], 'total_duration':[10,-5]},
])
def test_quality_rejects_bad(bad):
    with pytest.raises((pa.errors.SchemaErrors, ValueError)):
        check_quality_gates(pd.DataFrame(bad))


def test_retry_recovers():
    calls = []
    @retry(delay=0)
    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError('temporary')
        return 'ok'
    assert fn() == 'ok'
    assert len(calls) == 3


def test_retry_exhausted():
    calls = []
    @retry(delay=0)
    def fn():
        calls.append(1)
        raise ConnectionError('temporary')
    with pytest.raises(ConnectionError):
        fn()
    assert len(calls) == 3
