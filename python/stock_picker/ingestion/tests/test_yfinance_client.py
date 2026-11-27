from datetime import date, datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from stock_picker.ingestion.yfinance_client import (
    download_price_history,
    fetch_quotes,
    fetch_yahoo_quotes,
    quotes_from_history,
    quotes_from_intraday,
    quotes_from_snapshot,
)


def _quotes_at(clock, daily_available=True):
    """Different minute and auction closes expose stale Last precedence."""
    daily = pd.DataFrame(
        {"Open": [15.0, 15.1], "Close": [15.05, 15.38]},
        index=pd.to_datetime(["2026-11-25", clock.date().isoformat()]),
    )
    minutes = pd.DataFrame(
        {"Open": [15.0, 15.1], "Close": [15.05, 15.13]},
        index=pd.DatetimeIndex([
            datetime(2026, 11, 25, 15, 59, tzinfo=clock.tzinfo),
            clock.replace(hour=9, minute=30),
        ]),
    )

    def download(tickers, *, interval, **kwargs):
        if interval == "1d":
            return {"CSQR": daily} if daily_available else {}
        return {"CSQR": minutes}

    with (
        patch("stock_picker.ingestion.yfinance_client.datetime") as frozen,
        patch("stock_picker.ingestion.yfinance_client._download_in_chunks", side_effect=download) as fetch,
    ):
        frozen.now.return_value = clock
        result = fetch_yahoo_quotes(["CSQR"], as_of=clock.date(), prior_opens={})
    return result, [call.kwargs["interval"] for call in fetch.call_args_list]


def test_yahoo_prefers_daily_close_after_regular_and_early_bells():
    for day, hour in [("2026-11-27", 13), ("2026-11-30", 16)]:
        clock = datetime.fromisoformat(day).replace(hour=hour, tzinfo=ZoneInfo("America/New_York"))
        result, intervals = _quotes_at(clock)
        assert result["CSQR"]["last"] == 15.38
        assert intervals == ["1d"]


def test_yahoo_keeps_minute_quotes_during_session():
    clock = datetime(2026, 11, 27, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    result, intervals = _quotes_at(clock)
    assert result["CSQR"]["last"] == 15.13
    assert intervals == ["1m"]


def test_yahoo_falls_back_when_daily_close_is_unavailable():
    clock = datetime(2026, 11, 27, 14, 0, tzinfo=ZoneInfo("America/New_York"))
    result, intervals = _quotes_at(clock, daily_available=False)
    assert result["CSQR"]["last"] == 15.13
    assert intervals == ["1d", "1m"]


def test_download_price_history_splits_by_ticker():
    columns = pd.MultiIndex.from_product([["AAPL", "MSFT"], ["Open", "Close"]])
    index = pd.date_range("2026-01-01", periods=2)
    raw = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [1.1, 2.1, 3.1, 4.1]],
        index=index,
        columns=columns,
    )

    with patch("stock_picker.ingestion.yfinance_client.yf.download", return_value=raw) as mock_download:
        result = download_price_history(["AAPL", "MSFT"], period="6mo")

    mock_download.assert_called_once()
    assert mock_download.call_args.kwargs["threads"] is False
    assert set(result.keys()) == {"AAPL", "MSFT"}
    assert list(result["AAPL"].columns) == ["Open", "Close"]


def test_download_price_history_slices_multiindex_for_a_single_ticker():
    # yfinance still returns MultiIndex (ticker, field) columns for one ticker
    # when group_by="ticker" is set -- this must be sliced just like the
    # multi-ticker case, not returned as-is.
    columns = pd.MultiIndex.from_product([["SPY"], ["Open", "Close"]])
    index = pd.date_range("2026-01-01", periods=2)
    raw = pd.DataFrame([[1.0, 2.0], [1.1, 2.1]], index=index, columns=columns)

    with patch("stock_picker.ingestion.yfinance_client.yf.download", return_value=raw):
        result = download_price_history(["SPY"], period="6mo")

    assert set(result.keys()) == {"SPY"}
    assert list(result["SPY"].columns) == ["Open", "Close"]


def test_download_closes_yfinance_caches_after_error():
    with (
        patch("stock_picker.ingestion.yfinance_client.yf.download", side_effect=RuntimeError("failed")),
        patch("stock_picker.ingestion.yfinance_client._close_yfinance_caches") as close_caches,
    ):
        try:
            download_price_history(["AAPL"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("download should have failed")
    close_caches.assert_called_once()


def test_download_price_history_retries_names_yahoo_dropped_from_a_large_pull():
    # A 2000-name nightly pull often omits thin names. Those must come back
    # on the smaller retry, not stay missing from PriceStore forever.
    aapl = pd.DataFrame(
        [[1.0, 2.0]],
        index=pd.date_range("2026-01-01", periods=1),
        columns=pd.MultiIndex.from_product([["AAPL"], ["Open", "Close"]]),
    )
    omc = pd.DataFrame(
        [[3.0, 4.0]],
        index=pd.date_range("2026-01-01", periods=1),
        columns=pd.MultiIndex.from_product([["OMC"], ["Open", "Close"]]),
    )
    tickers = ["AAPL", "OMC"] + [f"T{i:03d}" for i in range(200)]

    def _download(tickers, **kwargs):
        names = list(tickers)
        if names == ["OMC"]:
            return omc
        if "OMC" in names and len(names) <= 20:
            return pd.concat([aapl, omc], axis=1)
        if "AAPL" in names:
            return aapl
        return pd.DataFrame()

    with patch("stock_picker.ingestion.yfinance_client.yf.download", side_effect=_download):
        result = download_price_history(tickers, period="6mo")

    assert "AAPL" in result
    assert "OMC" in result


def test_download_price_history_excludes_a_failed_ticker():
    # a ticker yfinance couldn't fetch (delisted, transient failure) comes back as
    # an all-NaN slice -- it must be excluded, not stored as an empty DataFrame.
    columns = pd.MultiIndex.from_product([["AAPL", "OMC"], ["Open", "Close"]])
    index = pd.date_range("2026-01-01", periods=2)
    raw = pd.DataFrame(
        [[1.0, 2.0, None, None], [1.1, 2.1, None, None]],
        index=index,
        columns=columns,
    )

    with patch("stock_picker.ingestion.yfinance_client.yf.download", return_value=raw):
        result = download_price_history(["AAPL", "OMC"], period="6mo")

    assert set(result.keys()) == {"AAPL"}


def test_download_price_history_defaults_to_two_years_without_adjustment_change():
    columns = pd.MultiIndex.from_product([["AAPL"], ["Open", "Close"]])
    raw = pd.DataFrame([[1.0, 2.0]], index=pd.date_range("2026-01-01", periods=1), columns=columns)

    with patch(
        "stock_picker.ingestion.yfinance_client.yf.download", return_value=raw
    ) as mock_download:
        download_price_history(["AAPL"])

    assert mock_download.call_args.kwargs["period"] == "2y"
    assert mock_download.call_args.kwargs["auto_adjust"] is False


def _daily(rows, start="2026-09-08"):
    index = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, index=index, columns=["Open", "High", "Low", "Close", "Volume"])


def test_quotes_from_history_uses_the_today_bar_not_iloc_last():
    # Yesterday 50 / today 51 -- iloc[-1] happens to be right here; the
    # as_of filter is what the next test proves is load-bearing.
    history = _daily(
        [[50.0, 51.0, 49.0, 50.5, 1000], [51.0, 52.0, 50.0, 51.5, 1100]],
        start="2026-09-08",
    )

    quotes = quotes_from_history({"MKC": history}, as_of=date(2026, 9, 9))

    assert quotes["MKC"]["open"] == 51.0
    assert quotes["MKC"]["last"] == 51.5
    assert quotes["MKC"]["prev_close"] == 50.5


def test_quotes_from_history_omits_a_ticker_with_no_today_bar():
    yesterday_only = _daily([[50.0, 51.0, 49.0, 50.5, 1000]], start="2026-09-08")

    quotes = quotes_from_history({"MKC": yesterday_only}, as_of=date(2026, 9, 9))

    assert quotes == {}


def test_quotes_from_history_keeps_a_large_today_open():
    history = _daily(
        [[52.0, 53.0, 51.0, 52.2, 5000], [95.01, 96.0, 51.0, 52.0, 200]],
        start="2026-09-08",
    )

    quotes = quotes_from_history({"SIG": history}, as_of=date(2026, 9, 9))

    assert quotes["SIG"]["open"] == 95.01


def _eastern_unix(year, month, day, hour=9, minute=30):
    dt = datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("America/New_York"))
    return int(dt.timestamp())


def test_quotes_from_snapshot_uses_regular_market_open_from_today():
    raw = [
        {
            "symbol": "SIG",
            "regularMarketOpen": 103.47,
            "regularMarketPrice": 96.07,
            "regularMarketPreviousClose": 102.48,
            "regularMarketTime": _eastern_unix(2026, 9, 10, 9, 31),
        }
    ]

    quotes = quotes_from_snapshot(raw, as_of=date(2026, 9, 10))

    assert quotes["SIG"] == {"open": 103.47, "last": 96.07, "prev_close": 102.48}


def test_quotes_from_snapshot_omits_a_stale_previous_session_quote():
    raw = [
        {
            "symbol": "SIG",
            "regularMarketOpen": 84.33,
            "regularMarketPrice": 81.28,
            "regularMarketPreviousClose": 85.30,
            "regularMarketTime": _eastern_unix(2026, 9, 8, 16, 0),
        }
    ]

    quotes = quotes_from_snapshot(raw, as_of=date(2026, 9, 10))

    assert quotes == {}


def test_drop_copied_prior_open_is_yesterdays_open_not_a_real_gap():
    from stock_picker.ingestion.yfinance_client import drop_copied_prior_opens

    quotes = {
        "WRBY": {"open": 23.18, "last": 26.71, "prev_close": 26.27},
        "PS": {"open": 52.96, "last": 56.16, "prev_close": 52.28},
    }
    kept = drop_copied_prior_opens(quotes, {"WRBY": 23.18, "PS": 49.32})
    assert "WRBY" not in kept
    assert kept["PS"]["open"] == 52.96


def test_quotes_from_snapshot_keeps_a_large_today_open():
    raw = [
        {
            "symbol": "TTAN",
            "regularMarketOpen": 56.35,
            "regularMarketPrice": 56.40,
            "regularMarketPreviousClose": 85.68,
            "regularMarketTime": _eastern_unix(2026, 9, 10, 9, 31),
        }
    ]

    quotes = quotes_from_snapshot(raw, as_of=date(2026, 9, 10))

    assert quotes["TTAN"]["open"] == 56.35


def test_quotes_from_intraday_uses_first_regular_session_print_on_as_of():
    index = pd.DatetimeIndex(
        [
            "2026-09-09 15:59:00",
            "2026-09-10 09:29:00",
            "2026-09-10 09:30:00",
            "2026-09-10 09:31:00",
        ],
        tz="America/New_York",
    )
    history = pd.DataFrame(
        {
            "Open": [80.0, 99.0, 103.47, 103.10],
            "High": [81.0, 99.0, 103.50, 103.20],
            "Low": [79.0, 99.0, 103.00, 102.90],
            "Close": [80.5, 99.0, 103.20, 102.80],
            "Volume": [1000, 10, 500, 400],
        },
        index=index,
    )

    quotes = quotes_from_intraday({"SIG": history}, as_of=date(2026, 9, 10))

    assert quotes["SIG"]["open"] == 103.47
    assert quotes["SIG"]["last"] == 102.80
    assert quotes["SIG"]["prev_close"] == 80.5


def test_quotes_from_intraday_omits_a_ticker_with_no_today_rth_bar():
    index = pd.DatetimeIndex(["2026-09-09 15:59:00"], tz="America/New_York")
    history = pd.DataFrame(
        {"Open": [80.0], "High": [81.0], "Low": [79.0], "Close": [80.5], "Volume": [1000]},
        index=index,
    )

    quotes = quotes_from_intraday({"SIG": history}, as_of=date(2026, 9, 10))

    assert quotes == {}


def test_fetch_quotes_uses_one_minute_open_even_when_snapshot_still_has_yesterday():
    stale_snapshot = [
        {
            "symbol": "WRBY",
            "regularMarketOpen": 23.18,
            "regularMarketPrice": 25.81,
            "regularMarketPreviousClose": 26.27,
            "regularMarketTime": _eastern_unix(2026, 9, 25, 9, 31),
        }
    ]
    index = pd.DatetimeIndex(
        ["2026-09-24 15:59:00", "2026-09-25 09:30:00"],
        tz="America/New_York",
    )
    minute_history = pd.DataFrame(
        {
            "Open": [26.27, 26.27],
            "High": [26.30, 26.40],
            "Low": [26.20, 26.20],
            "Close": [26.27, 26.35],
            "Volume": [1000, 500],
        },
        index=index,
    )

    with (
        patch("stock_picker.ingestion.polygon_client.fetch_polygon_quotes", return_value={}),
        patch("stock_picker.ingestion.finnhub_client.fetch_finnhub_quotes", return_value={}),
        patch("stock_picker.ingestion.yfinance_client.prior_session_opens", return_value={"WRBY": 23.18}),
        patch(
            "stock_picker.ingestion.yfinance_client.fetch_quote_snapshots",
            return_value=stale_snapshot,
        ),
        patch(
            "stock_picker.ingestion.yfinance_client.download_price_history",
            return_value={"WRBY": minute_history},
        ) as mock_download,
    ):
        quotes = fetch_quotes(["WRBY"], as_of=date(2026, 9, 25), prior_opens={"WRBY": 23.18})

    assert quotes["WRBY"]["open"] == 26.27
    assert mock_download.call_args.kwargs["interval"] == "1m"


def test_fetch_quotes_falls_back_to_intraday_when_yahoo_snapshot_is_not_today():
    stale_snapshot = [
        {
            "symbol": "SIG",
            "regularMarketOpen": 84.33,
            "regularMarketPrice": 81.28,
            "regularMarketPreviousClose": 85.30,
            "regularMarketTime": _eastern_unix(2026, 9, 8, 16, 0),
        }
    ]
    index = pd.DatetimeIndex(
        ["2026-09-09 15:59:00", "2026-09-10 09:30:00"],
        tz="America/New_York",
    )
    minute_history = pd.DataFrame(
        {
            "Open": [80.0, 103.47],
            "High": [81.0, 103.50],
            "Low": [79.0, 103.00],
            "Close": [80.5, 103.20],
            "Volume": [1000, 500],
        },
        index=index,
    )

    with (
        patch("stock_picker.ingestion.polygon_client.fetch_polygon_quotes", return_value={}),
        patch("stock_picker.ingestion.finnhub_client.fetch_finnhub_quotes", return_value={}),
        patch(
            "stock_picker.ingestion.yfinance_client.fetch_quote_snapshots",
            return_value=stale_snapshot,
        ),
        patch(
            "stock_picker.ingestion.yfinance_client.download_price_history",
            return_value={"SIG": minute_history},
        ) as mock_download,
    ):
        quotes = fetch_quotes(["SIG"], as_of=date(2026, 9, 10))

    assert quotes["SIG"]["open"] == 103.47
    assert mock_download.call_args.kwargs["interval"] == "1m"
