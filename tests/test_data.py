import numpy as np
import pandas as pd
import pytest

from strats import data

DAYS = pd.bdate_range("2020-01-01", "2020-03-31")
CLEAN = pd.Series(100 * 1.001 ** np.arange(len(DAYS)), index=DAYS)


def fake_source(monkeypatch, series):
    calls = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        return series[symbol].loc[pd.Timestamp(start) : pd.Timestamp(end)]

    monkeypatch.setitem(data.SOURCES, "fake", fetch)
    return calls


def test_second_load_reads_cache(monkeypatch, tmp_path):
    calls = fake_source(monkeypatch, {"A": CLEAN, "B": CLEAN * 2})
    first = data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert len(calls) == 2

    again = data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    inner = data.load(["B"], "2020-02-01", "2020-02-29", "fake", tmp_path)

    assert len(calls) == 2
    pd.testing.assert_frame_equal(again, first, check_freq=False)
    assert inner.index[0] == pd.Timestamp("2020-02-03")
    assert inner.index[-1] == pd.Timestamp("2020-02-28")
    assert list(first.columns) == ["A", "B"]


def test_load_past_cached_range_refetches(monkeypatch, tmp_path):
    calls = fake_source(monkeypatch, {"A": CLEAN})
    data.load(["A"], "2020-01-01", "2020-01-31", "fake", tmp_path)
    prices = data.load(["A"], "2020-01-01", "2020-03-31", "fake", tmp_path)

    assert len(calls) == 2
    assert prices.index[-1] == pd.Timestamp("2020-03-31")
    pd.testing.assert_series_equal(prices["A"], CLEAN, check_names=False, check_freq=False)


@pytest.mark.parametrize(
    "plant, message",
    [
        (lambda s: s.drop(pd.Timestamp("2020-02-14")), "no price on 2020-02-14"),
        (lambda s: s.where(s.index != "2020-02-14"), "no price on 2020-02-14"),
        (lambda s: s.where(s.index != "2020-02-14", 0.0), "price <= 0 on 2020-02-14"),
        (lambda s: s.where(s.index != "2020-02-14", s * 1.5), "move over 40% on 2020-02-14"),
    ],
    ids=["gap", "nan", "zero", "jump"],
)
def test_integrity_checks_reject_bad_prices(monkeypatch, tmp_path, plant, message):
    fake_source(monkeypatch, {"A": CLEAN, "B": plant(CLEAN)})
    with pytest.raises(data.DataIntegrityError, match=f"B: .*{message}"):
        data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
