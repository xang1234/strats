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


def test_load_never_caches_today_or_claims_it(monkeypatch, tmp_path):
    """A load on a trading day stops at yesterday, and a later load still gets that day."""
    calls = fake_source(monkeypatch, {"A": CLEAN, "B": CLEAN * 2})
    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2020-02-14"))
    on_the_day = data.load(["A"], "2020-01-01", "2020-02-14", "fake", tmp_path)
    assert on_the_day.index[-1] == pd.Timestamp("2020-02-13")

    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2020-02-17"))
    later = data.load(["A", "B"], "2020-01-01", "2020-02-14", "fake", tmp_path)
    assert later.index[-1] == pd.Timestamp("2020-02-14")
    assert len(calls) == 3  # A refetched because its cache ended before the 14th


def test_rejected_load_is_refetched_after_the_vendor_fixes_it(monkeypatch, tmp_path):
    bad = {"A": CLEAN, "B": CLEAN.drop(pd.Timestamp("2020-02-14"))}
    fake_source(monkeypatch, bad)
    with pytest.raises(data.DataIntegrityError, match="B: no price on 2020-02-14"):
        data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)

    fake_source(monkeypatch, {"A": CLEAN, "B": CLEAN * 2})
    prices = data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    pd.testing.assert_series_equal(prices["B"], CLEAN * 2, check_names=False, check_freq=False)


def test_load_extending_earlier_keeps_the_cached_tail(monkeypatch, tmp_path):
    calls = fake_source(monkeypatch, {"A": CLEAN})
    data.load(["A"], "2020-02-01", "2020-03-31", "fake", tmp_path)
    data.load(["A"], "2020-01-01", "2020-01-31", "fake", tmp_path)
    whole = data.load(["A"], "2020-01-01", "2020-03-31", "fake", tmp_path)

    assert len(calls) == 2
    pd.testing.assert_series_equal(whole["A"], CLEAN, check_names=False, check_freq=False)


def test_cached_range_with_no_trading_days_raises_like_a_fresh_one(monkeypatch, tmp_path):
    fake_source(monkeypatch, {"A": CLEAN})
    data.load(["A"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    with pytest.raises(data.DataIntegrityError, match="no prices"):
        data.load(["A"], "2020-01-04", "2020-01-05", "fake", tmp_path)


@pytest.mark.parametrize(
    "plant, message",
    [
        (lambda s: s.where(s.index != "2020-02-14", -5.0), "price <= 0 on 2020-02-14"),
        (lambda s: s.where(s.index != "2020-02-14", s * 0.5), "move over 40% on 2020-02-14"),
        (lambda s: pd.concat([s, s.iloc[[10]]]).sort_index(), "duplicated or out of order"),
    ],
    ids=["negative", "crash", "duplicate"],
)
def test_more_bad_prices_are_rejected_and_not_cached(monkeypatch, tmp_path, plant, message):
    fake_source(monkeypatch, {"B": plant(CLEAN)})
    with pytest.raises(data.DataIntegrityError, match=message):
        data.load(["B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert not (tmp_path / "fake" / "B.parquet").exists()


def test_unsorted_source_is_rejected_not_truncated(monkeypatch, tmp_path):
    fake_source(monkeypatch, {"B": CLEAN})
    monkeypatch.setitem(data.SOURCES, "fake", lambda symbol, start, end: CLEAN[::-1])
    with pytest.raises(data.DataIntegrityError, match="duplicated or out of order"):
        data.load(["B"], "2020-01-01", "2020-03-31", "fake", tmp_path)


def test_range_ending_before_it_starts_raises_without_fetching(monkeypatch, tmp_path):
    calls = fake_source(monkeypatch, {"A": CLEAN})
    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2020-02-14"))
    with pytest.raises(data.DataIntegrityError, match="empty range"):
        data.load(["A"], "2020-02-14", "2020-02-14", "fake", tmp_path)
    assert calls == []


def test_none_bounds_mean_all_history_up_to_yesterday(monkeypatch, tmp_path):
    fake_source(monkeypatch, {"A": CLEAN})
    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2020-03-31"))
    prices = data.load(["A"], None, None, "fake", tmp_path)
    assert prices.index[0] == pd.Timestamp("2020-01-01")
    assert prices.index[-1] == pd.Timestamp("2020-03-30")


def test_gap_cached_by_a_one_symbol_load_is_refetched_once_another_symbol_exposes_it(
    monkeypatch, tmp_path
):
    fake_source(monkeypatch, {"A": CLEAN.drop(pd.Timestamp("2020-02-14")), "B": CLEAN})
    data.load(["A"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    with pytest.raises(data.DataIntegrityError, match="A: no price on 2020-02-14"):
        data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)

    fake_source(monkeypatch, {"A": CLEAN, "B": CLEAN})
    prices = data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert pd.Timestamp("2020-02-14") in prices.index
