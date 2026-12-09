from datetime import timedelta

import polars as pl

from liq.examples.data.fixtures import btc_usdt_fixture, btc_usdt_year_fixture
from liq.examples.models.baseline import buy_and_hold
from liq.examples.models.ema_cross import EMACrossModel
from liq.examples.models.linear import LinearSignalModel
from liq.examples.pipelines.pipeline import fit_pipeline


def test_synthetic_fixtures() -> None:
    small = btc_usdt_fixture()
    year = btc_usdt_year_fixture()
    assert small.equals(btc_usdt_fixture())
    assert small.height == 240
    assert year.height == 365 * 24 * 60
    assert year["timestamp"][-1] - year["timestamp"][0] == timedelta(minutes=year.height - 1)
    for df in (small, year):
        assert df.columns == ["timestamp", "open", "high", "low", "close", "volume"]
        assert df.select(
            (
                (pl.col("low") <= pl.min_horizontal("open", "close"))
                & (pl.col("high") >= pl.max_horizontal("open", "close"))
                & (pl.col("low") > 0)
                & (pl.col("volume") > 0)
            ).all()
        ).item()


def test_pipeline_and_models_smoke() -> None:
    df = btc_usdt_fixture()
    pipeline = fit_pipeline(df)
    # baseline orders
    bh_orders = buy_and_hold(df, symbol="BTC_USDT")
    assert bh_orders

    # model fit/predict
    model = LinearSignalModel().fit(df)
    orders = model.predict(df, symbol="BTC_USDT")
    # may be zero depending on data; just ensure no crash
    assert orders is not None

    # ema model should produce at least one order on the uptrend fixture
    ema_orders = EMACrossModel().predict(df, "BTC_USDT")
    assert ema_orders

    # ensure pipeline can transform returns
    mid = (df["high"] + df["low"]) / 2
    rets = mid.pct_change().fill_null(0).to_list()
    transformed = pipeline.transform(rets)
    assert len(transformed) == len(rets)
