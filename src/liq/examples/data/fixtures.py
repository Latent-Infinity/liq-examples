"""Deterministic synthetic BTC price bars for offline examples, not market data."""

from datetime import UTC, datetime, timedelta

import polars as pl


def _synthetic_bars(minutes: int) -> pl.DataFrame:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                start, start + timedelta(minutes=minutes - 1), interval="1m", eager=True
            ),
            "minute": pl.int_range(0, minutes, eager=True),
        }
    ).with_columns(
        (40_000.0 + pl.col("minute") * 0.02 + (pl.col("minute") / 180).sin() * 100).alias("close")
    )
    return (
        frame.with_columns(pl.col("close").shift(1).fill_null(pl.col("close")).alias("open"))
        .with_columns(
            (pl.max_horizontal("open", "close") + 5.0).alias("high"),
            (pl.min_horizontal("open", "close") - 5.0).alias("low"),
            pl.lit(1.0).alias("volume"),
        )
        .select("timestamp", "open", "high", "low", "close", "volume")
    )


def btc_usdt_fixture() -> pl.DataFrame:
    """Return a small synthetic uptrend for offline examples."""
    return _synthetic_bars(240)


def btc_usdt_year_fixture() -> pl.DataFrame:
    """Return 365 days of synthetic minute bars, not historical BTC prices."""
    return _synthetic_bars(365 * 24 * 60)
