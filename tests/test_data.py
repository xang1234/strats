import json

import numpy as np
import pandas as pd
import pytest
from yfinance.exceptions import YFException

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


def test_splice_chains_base_returns_onto_the_first_real_close(monkeypatch, tmp_path):
    base = CLEAN * (1 + 0.01 * np.sin(np.arange(len(DAYS))))
    real = (CLEAN * 3).loc["2020-03-02":]
    fake_source(monkeypatch, {"BASE": base, "INV": real})
    monkeypatch.setitem(data.SPLICES, "INV", ("BASE", -1.0))

    inv = data.load(["INV"], "2020-01-01", "2020-03-31", "fake", tmp_path)["INV"]

    before = inv.loc[:"2020-03-02"].pct_change().dropna()
    expected = -base.loc[:"2020-03-02"].pct_change().dropna()
    pd.testing.assert_series_equal(before, expected, check_names=False, check_freq=False)
    after = inv.loc["2020-03-02":]
    pd.testing.assert_series_equal(after, real, check_names=False, check_freq=False)
    assert inv.index[0] == DAYS[0]


def test_splice_reaches_the_listing_when_the_load_ends_before_it(monkeypatch, tmp_path):
    real = CLEAN.loc["2020-03-02":]
    fake_source(monkeypatch, {"BASE": CLEAN, "INV": real})
    monkeypatch.setitem(data.SPLICES, "INV", ("BASE", -1.0))
    inv = data.load(["INV"], "2020-01-01", "2020-01-31", "fake", tmp_path)["INV"]
    assert inv.index[-1] == pd.Timestamp("2020-01-31")


def test_index_quotes_on_market_holidays_are_dropped(monkeypatch, tmp_path):
    holiday = pd.Timestamp("2020-02-17")
    fake_source(monkeypatch, {"A": CLEAN.drop(holiday), "^IDX": CLEAN})
    prices = data.load(["A", "^IDX"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert holiday not in prices.index
    alone = data.load(["^IDX"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert holiday in alone.index


SVIX_DAILY_TRACKING_ERROR = 0.0075  # measured std 0.0051 over 2022-03-30..2026-11-27


def test_synthetic_svix_tracks_real_svix(tmp_path):
    """-1x VIXY against real SVIX on Yahoo, and the splice into real SVIX has no jump."""
    try:
        prices = data.load(["SVIX", "VIXY"], "2022-01-01", "2026-11-27", cache_dir=tmp_path)
    except (OSError, json.JSONDecodeError, YFException) as unreachable:  # incl. HTML 502 pages
        pytest.skip(f"Yahoo unavailable: {unreachable}")
    returns = prices.pct_change()
    listed = pd.Timestamp("2022-03-30")
    synthetic, real = -returns["VIXY"].loc[listed:], returns["SVIX"].loc[listed:]
    assert (synthetic - real).iloc[1:].std() < SVIX_DAILY_TRACKING_ERROR
    assert returns.loc[listed, "SVIX"] == pytest.approx(-returns.loc[listed, "VIXY"])


def test_a_gap_in_the_splice_base_raises_instead_of_inventing_flat_prices(monkeypatch, tmp_path):
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    base = pd.Series(100 * 1.001 ** np.arange(len(days)), index=days)
    real = pd.Series(50.0, index=days[days >= "2020-03-02"])
    sources = {"VIXY": base.where(base.index != "2020-02-14"), "SVIX": real}
    monkeypatch.setitem(
        data.SOURCES, "fake", lambda s, a, b: sources[s].loc[pd.Timestamp(a) : pd.Timestamp(b)]
    )
    monkeypatch.setattr(data, "_today", lambda: pd.Timestamp("2020-04-01"))
    with pytest.raises(data.DataIntegrityError, match="VIXY"):
        data.load(["SVIX"], "2020-01-01", "2020-03-31", "fake", tmp_path)
    assert not (tmp_path / "fake" / "SVIX.parquet").exists()


def test_a_symbol_with_no_history_in_range_raises_and_keeps_the_cache(monkeypatch, tmp_path):
    late = CLEAN.loc["2020-03-02":]  # lists after the requested range ends
    fake_source(monkeypatch, {"A": CLEAN, "B": late})
    data.load(["A", "B"], "2020-01-01", "2020-03-31", "fake", tmp_path)  # caches both

    with pytest.raises(data.DataIntegrityError, match=r"\['B'\] have no prices"):
        data.load(["A", "B"], "2020-01-01", "2020-02-14", "fake", tmp_path)
    assert (tmp_path / "fake" / "A.parquet").exists()
    assert (tmp_path / "fake" / "B.parquet").exists()


def test_yahoo_with_no_bars_in_range_is_a_data_error_not_a_crash(monkeypatch, tmp_path):
    from yfinance.exceptions import YFPricesMissingError

    class NoBars:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            raise YFPricesMissingError(self.symbol, "")

    monkeypatch.setattr(data.yf, "Ticker", NoBars)
    with pytest.raises(data.DataIntegrityError, match="returned no prices"):
        data.load(["DBC"], "2005-01-01", "2005-12-30", cache_dir=tmp_path)


def test_the_official_close_source_skips_the_dividend_adjustment(monkeypatch, tmp_path):
    """IEF paid 0.311 on 2026-11-02: Yahoo's adjusted close for 10-30 is 91.449, its close 91.76."""

    class Yahoo:
        def __init__(self, symbol):
            pass

        def history(self, start, end, auto_adjust, raise_errors):
            days = pd.DatetimeIndex(["2026-10-30", "2026-11-02"], tz="America/New_York")
            return pd.DataFrame({"Close": [91.449 if auto_adjust else 91.76, 91.5]}, index=days)

    monkeypatch.setattr(data.yf, "Ticker", Yahoo)
    days = ("2026-10-30", "2026-11-02")
    official = data.load(["IEF"], *days, source="yfinance-close", cache_dir=tmp_path)
    assert official["IEF"].tolist() == [91.76, 91.5]
    assert data.load(["IEF"], *days, cache_dir=tmp_path)["IEF"].tolist() == [91.449, 91.5]
