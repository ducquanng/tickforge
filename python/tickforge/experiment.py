"""The whole experiment, in the order it runs:

1. build_dataset   trades -> one-minute bars -> features and targets
2. predict         walk forward one day at a time, every model trained on
                   the 21 days before it, with the label horizon purged
3. score_*         compare out-of-sample forecasts against the baselines
4. backtest        trade the return forecast on the real trade tape

Every number reported comes from days the models never saw.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from tickforge import backtest, metrics
from tickforge.bars import make_bars, regular_grid
from tickforge.data import TickStore, date_range
from tickforge.features import build_features
from tickforge.labels import forward_log_rv, forward_return
from tickforge.models import GBM, HAR, Column, RidgeModel, Zero
from tickforge.validation import WalkForward, assert_no_overlap

DAY_MS = 86_400_000
TARGETS = ["y_ret", "y_vol", "close"]


@dataclass
class ExperimentConfig:
    symbol: str = "BTCUSDT"
    cross_symbol: str | None = "ETHUSDT"  # its returns and flow are extra features
    start: dt.date = dt.date(2026, 8, 1)
    end: dt.date = dt.date(2026, 9, 30)
    bar_ms: int = 60_000
    ret_horizon: int = 5  # minutes ahead for the return target
    vol_horizon: int = 30  # minutes ahead for the volatility target
    train_days: int = 21
    notional: float = 10_000.0  # position size in the backtest, USD
    thresholds_bps: tuple[float, ...] = (0.0, 2.0, 4.0, 8.0)
    tick_size: float = 0.1
    seed: int = 0

    @property
    def bars_per_day(self) -> int:
        return DAY_MS // self.bar_ms


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    preds: pd.DataFrame  # out-of-sample forecasts: columns "<target>|<model>", plus the targets
    return_table: pd.DataFrame
    vol_table: pd.DataFrame
    backtests: pd.DataFrame
    daily_pnl: dict[str, pd.Series] = field(default_factory=dict)
    importance: pd.Series | None = None
    n_folds: int = 0


# ---- 1. data ---------------------------------------------------------------


def bars_from_store(store: TickStore, symbol: str, cfg: ExperimentConfig) -> pd.DataFrame:
    """One-minute bars for the whole period, built one day at a time.

    The trades of the bar still forming at midnight are carried into the next
    day, so the result is the same as one pass over all trades.
    """
    out, carry = [], None
    for day in date_range(cfg.start, cfg.end):
        trades = store.read("aggTrades", symbol, day, day)
        if carry is not None and len(carry):
            trades = pd.concat([carry, trades], ignore_index=True)
        bars = make_bars(trades, cfg.bar_ms)
        cut = bars["close_ts"].iloc[-1] if len(bars) else trades["ts"].iloc[0]
        carry = trades[trades["ts"] >= cut]
        out.append(bars)
    return regular_grid(pd.concat(out, ignore_index=True), cfg.bar_ms)


def build_dataset(store: TickStore, cfg: ExperimentConfig) -> pd.DataFrame:
    """Features plus targets, one row per minute, indexed by bar close time."""
    bars = bars_from_store(store, cfg.symbol, cfg)
    try:
        depth = store.read("bookDepth", cfg.symbol, cfg.start, cfg.end)
    except FileNotFoundError:
        depth = None
    others = None
    if cfg.cross_symbol:
        other = bars_from_store(store, cfg.cross_symbol, cfg)
        others = {"x": other.set_index("close_ts").reindex(bars["close_ts"]).ffill().reset_index()}

    ds = build_features(bars, depth, others)
    close = pd.Series(bars["close"].to_numpy(), index=ds.index)
    ds["y_ret"] = forward_return(close, cfg.ret_horizon)
    ds["y_vol"] = forward_log_rv(close, cfg.vol_horizon)
    ds["close"] = close
    # Skip the first day (the longest rolling window is one day) and rows without a label yet.
    return ds.iloc[1440:].dropna(subset=["y_ret", "y_vol", "rv_1440"])


# ---- 2. walk-forward predictions -------------------------------------------


def return_models(seed: int) -> dict:
    return {
        "zero (random walk)": Zero(),
        "momentum (ret_5)": Column("ret_5", fit_scale=True),
        "order flow (ofi_5)": Column("ofi_5", fit_scale=True),
        "ridge": RidgeModel(),
        "lightgbm": GBM(seed=seed),
    }


def vol_models(seed: int) -> dict:
    return {
        "persistence (rv_30)": Column("rv_30", log=True),
        "ewma": Column("ewma_vol", log=True),
        "HAR": HAR(),
        "lightgbm": GBM(seed=seed),
    }


def predict(ds: pd.DataFrame, cfg: ExperimentConfig) -> tuple[pd.DataFrame, pd.Series, int]:
    """Out-of-sample forecasts of every model, one test day at a time."""
    X = ds.drop(columns=TARGETS)
    purge = max(cfg.ret_horizon, cfg.vol_horizon)
    first_midnight = int(np.argmax((ds.index.to_numpy() - cfg.bar_ms) % DAY_MS == 0))
    folds = WalkForward(train_size=cfg.train_days * cfg.bars_per_day - purge, test_size=cfg.bars_per_day, horizon=purge)

    days, importances = [], []
    for train, test in folds.split(len(ds) - first_midnight):
        train, test = train + first_midnight, test + first_midnight
        assert_no_overlap(train, test, purge)
        day = ds.iloc[test][TARGETS].copy()
        for target, models in (("y_ret", return_models(cfg.seed)), ("y_vol", vol_models(cfg.seed))):
            for name, model in models.items():
                model.fit(X.iloc[train], ds[target].iloc[train])
                day[f"{target}|{name}"] = model.predict(X.iloc[test])
                if target == "y_ret" and isinstance(model, GBM):
                    importances.append(model.importance())
        days.append(day)

    importance = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    return pd.concat(days), importance / importance.sum(), len(days)


# ---- 3. scoring --------------------------------------------------------------


def day_of(index: pd.Index) -> np.ndarray:
    """UTC day number of each bar (a bar closing exactly at midnight belongs to the day before)."""
    return (np.asarray(index, dtype=np.int64) - 1) // DAY_MS


def daily_t(loss: pd.Series, benchmark_loss: pd.Series, day: np.ndarray) -> tuple[float, float]:
    """Is the model's loss lower than the benchmark's? Returns the t-statistic of
    the daily mean improvement and the share of days the model was better."""
    gain = (benchmark_loss - loss).groupby(day).mean()
    if len(gain) < 2 or gain.std(ddof=1) == 0:
        return float("nan"), float("nan")
    return float(gain.mean() / (gain.std(ddof=1) / np.sqrt(len(gain)))), float((gain > 0).mean())


def score_returns(preds: pd.DataFrame) -> pd.DataFrame:
    """Return forecasts against the zero forecast."""
    y, day, rows = preds["y_ret"], day_of(preds.index), []
    for col in [c for c in preds if c.startswith("y_ret|")]:
        p = preds[col]
        t, share = daily_t((y - p) ** 2, y**2, day)
        rows.append(
            {
                "model": col.split("|")[1],
                "IC": metrics.information_coefficient(y.to_numpy(), p.to_numpy()),
                "hit_rate": metrics.hit_rate(y.to_numpy(), p.to_numpy()),
                "R2_oos_vs_zero_bps": 1e4 * metrics.r2_oos(y, p, 0.0),
                "t_vs_zero": t,
                "days_beating_zero": share,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def score_volatility(preds: pd.DataFrame) -> pd.DataFrame:
    """Volatility forecasts against HAR, the standard benchmark."""
    y, har, day, rows = preds["y_vol"], preds["y_vol|HAR"], day_of(preds.index), []
    for col in [c for c in preds if c.startswith("y_vol|")]:
        p = preds[col]
        t, share = daily_t((y - p) ** 2, (y - har) ** 2, day) if col != "y_vol|HAR" else (float("nan"), float("nan"))
        rows.append(
            {
                "model": col.split("|")[1],
                "MSE_log_rv": float(np.mean((y - p) ** 2)),
                "QLIKE": metrics.qlike(y, p),
                "R2_oos_vs_HAR": metrics.r2_oos(y, p, har.to_numpy()),
                "t_vs_HAR": t,
                "days_beating_HAR": share,
            }
        )
    return pd.DataFrame(rows).set_index("model")


# ---- 4. backtest -------------------------------------------------------------


def strategies(cfg: ExperimentConfig) -> list[tuple[str, float, backtest.Costs]]:
    """(name, entry threshold in bps, execution costs) for every configuration tried."""
    taker = backtest.Costs(tick_size=cfg.tick_size)
    maker = backtest.Costs(tick_size=cfg.tick_size, maker=True)
    out = []
    for th in cfg.thresholds_bps:
        out.append((f"taker, {th:g} bps threshold", th, taker))
        out.append((f"maker, {th:g} bps threshold", th, maker))
    # Reference only: the same trades with no fees. Not counted as a trial.
    out.append(("taker, 0 bps threshold, zero fees", 0.0, backtest.Costs(tick_size=cfg.tick_size, taker_fee_bps=0.0)))
    return out


def run_backtests(store: TickStore, preds: pd.DataFrame, cfg: ExperimentConfig, model: str = "lightgbm"):
    """Trade the return forecast on the trade tape, one day at a time, flat at
    each day's end. Returns a summary per strategy and each strategy's daily PnL."""
    configs = strategies(cfg)
    forecast, price, day = preds[f"y_ret|{model}"].to_numpy(), preds["close"].to_numpy(), day_of(preds.index)
    daily = {name: {} for name, _, _ in configs}
    totals = {name: {"fees": 0.0, "turnover": 0.0, "fills": 0, "cancelled": 0} for name, _, _ in configs}

    for d in np.unique(day):
        today = day == d
        date = dt.datetime.fromtimestamp(int(d) * 86_400, dt.timezone.utc).date()
        trades = store.read("aggTrades", cfg.symbol, date, date)
        decision_ts = preds.index[today].to_numpy(dtype=np.int64)
        for name, threshold, costs in configs:
            target = backtest.threshold_targets(forecast[today], price[today], threshold * 1e-4, cfg.notional)
            target[-1] = 0.0  # end every day flat
            r = backtest.run(trades, decision_ts, target, costs)
            daily[name][int(d)] = r.final_equity
            totals[name]["fees"] += r.total_fees
            totals[name]["turnover"] += r.turnover
            totals[name]["fills"] += len(r.fills)
            totals[name]["cancelled"] += r.n_cancelled

    pnl = {name: pd.Series(v).sort_index() for name, v in daily.items()}
    trials = [name for name, _, _ in configs if "zero fees" not in name]
    trial_sharpes = np.array([metrics.sharpe(pnl[name].to_numpy()) for name in trials])
    rows = [summarise(name, pnl[name].to_numpy(), totals[name], trial_sharpes if name in trials else None) for name, _, _ in configs]
    return pd.DataFrame(rows).set_index("strategy"), pnl


def summarise(name: str, p: np.ndarray, totals: dict, trial_sharpes: np.ndarray | None) -> dict:
    """One row of the backtest table from a strategy's daily PnL."""
    varies = len(p) > 2 and p.std() > 0
    return {
        "strategy": name,
        "net_pnl_usd": p.sum(),
        "pnl_bps_of_turnover": 1e4 * p.sum() / totals["turnover"] if totals["turnover"] else float("nan"),
        "fees_usd": totals["fees"],
        "turnover_usd": totals["turnover"],
        "fills": totals["fills"],
        "cancelled": totals["cancelled"],
        "sharpe_annual": metrics.sharpe(p, 365),
        "max_drawdown_usd": metrics.max_drawdown(np.cumsum(p)),
        "deflated_sharpe": metrics.deflated_sharpe(p, trial_sharpes) if trial_sharpes is not None and varies else float("nan"),
        "t_stat": float(stats.ttest_1samp(p, 0.0).statistic) if varies else float("nan"),
    }


# ---- everything ------------------------------------------------------------


def run_experiment(store: TickStore, cfg: ExperimentConfig) -> ExperimentResult:
    ds = build_dataset(store, cfg)
    preds, importance, n_folds = predict(ds, cfg)
    backtests, pnl = run_backtests(store, preds, cfg)
    return ExperimentResult(cfg, preds, score_returns(preds), score_volatility(preds), backtests, pnl, importance, n_folds)
