# tickforge

Can machine learning predict crypto prices from tick data, once the test is honest and trading costs are real?

I built a research pipeline to answer that on two months of Binance futures trades (140.6 million trades, BTC and ETH). The answer has two parts:

- **Volatility can be predicted, and ML helps.** A LightGBM model beats the standard HAR benchmark by 8.3% (BTC) and 6.8% (ETH) on days it never saw.
- **Price direction cannot, at least not with these features.** No model beats simply forecasting "no change", and trading the forecast loses about what it pays in fees.

## Why crypto

Crypto is the only major market where every historical trade is free to download. Binance publishes all of them, with which side was the aggressor, at [data.binance.vision](https://data.binance.vision). Tick data for stocks and futures has to be bought.

## Results

Each test day is predicted by models trained only on the 21 days before it. That gives 38 test days (23 August to 29 September 2026) per coin. Full tables: [`results/`](results/).

### Volatility over the next 30 minutes

Lower error is better. "vs HAR" is the improvement over the HAR model.

| Model | BTC error (MSE) | BTC vs HAR | ETH error (MSE) | ETH vs HAR |
|---|---:|---:|---:|---:|
| Last 30 minutes' volatility | 0.148 | −22.5% | 0.167 | −25.9% |
| Exponential average | 0.126 | −4.0% | 0.143 | −8.1% |
| HAR (Corsi, 2009) | 0.121 | 0 | 0.132 | 0 |
| **LightGBM** | **0.111** | **+8.3%** | **0.123** | **+6.8%** |

LightGBM was better than HAR on 30 of 38 days for BTC and 33 of 38 for ETH.

![BTC volatility forecast accuracy against HAR](results/BTCUSDT_vol_vs_har.png)

### Price change over the next 5 minutes

R² compares each model with forecasting zero change; negative means worse than zero.

| Model | BTC R² | ETH R² |
|---|---:|---:|
| Forecast zero change | 0 | 0 |
| Momentum | −0.10% | −0.15% |
| Order-flow imbalance | −0.07% | −0.05% |
| Ridge regression | −0.94% | −1.38% |
| LightGBM | −4.49% | −4.45% |

The more flexible the model, the worse it does: it fits noise.

### Trading the forecast

The LightGBM forecast is traded with a $10,000 position against the real sequence of trades: long or short when the forecast passes a threshold, otherwise flat, and flat at the end of each day.

| Strategy (BTC) | Net profit | Fees paid | Amount traded |
|---|---:|---:|---:|
| No fees (for reference) | +$58 | $0 | $166M |
| Market orders | −$83,098 | $83,156 | $166M |
| Market orders, only strong forecasts (> 8 bps) | −$3,499 | $3,454 | $6.9M |
| Limit orders | −$37,957 | $23,910 | $120M |

Without fees the strategy makes nothing. With fees it loses the fee on every trade. ETH is the same.

![BTC backtest](results/BTCUSDT_backtest.png)

## How the test stays honest

- **No peeking at the future.** Every feature at time *t* uses only data from before *t*. A test recomputes the features with the future deleted or scrambled and checks that nothing changes.
- **No overlap between training and test data.** A 30-minute target overlaps the next 29 rows, so the last 30 minutes before each test day are left out of training.
- **Baselines run through the same code.** Simple benchmarks and LightGBM are trained, tested and scored identically.
- **A planted leak is caught.** Giving the model its own answer as a feature makes it look nearly perfect, which shows the pipeline would detect a real edge.
- **Many tries are penalised.** The backtest reports the deflated Sharpe ratio, which discounts the best result by the number of strategies tried.

## How it works

```
Binance archive ─► data.py ─► bars.py ─► features.py ─► experiment.py ─► report.py ─► results/
                  download    1-minute    point-in-time   walk-forward     tables and
                  and store   bars (Rust) features        models + Rust    charts
                                                          backtest
```

| File | What it does |
|---|---|
| `rust/src/bars.rs` | Groups trades into one-minute bars |
| `rust/src/engine.rs` | Replays the trade tape and fills orders, with fees and 50 ms of delay |
| `python/tickforge/data.py` | Downloads and stores the Binance data |
| `python/tickforge/features.py` | Volatility, order-flow and order-book features |
| `python/tickforge/labels.py` | The targets: future return and future volatility |
| `python/tickforge/validation.py` | Walk-forward splits with the overlap removed |
| `python/tickforge/models.py` | Benchmarks, HAR, ridge and LightGBM behind one interface |
| `python/tickforge/metrics.py` | Error measures and the deflated Sharpe ratio |
| `python/tickforge/experiment.py` | The whole experiment, in the order it runs |

The parts that touch individual trades are in Rust: one day of BTC (1.3 million trades) is turned into bars in about 10 ms and backtested in about 8 ms.

**How fills are simulated.** The free data has trades but no historical bid/ask quotes, so quotes are rebuilt from trades. Market orders pay the spread and a 5 bps fee. Limit orders fill only if a later trade goes *through* their price, which assumes the worst place in the queue.

## Run it

Needs Python 3.10+ and Rust.

```bash
pip install -e ".[dev]" matplotlib
python examples/quickstart.py          # small demo on simulated trades, no download

tickforge ingest --start 2026-08-01 --end 2026-09-30     # about 800 MB
tickforge run --symbol BTCUSDT --cross-symbol ETHUSDT --start 2026-08-01 --end 2026-09-30
tickforge run --symbol ETHUSDT --cross-symbol BTCUSDT --start 2026-08-01 --end 2026-09-30

pytest && cargo test --no-default-features
```

## Limitations

- Two months is one market regime; the results may not hold in another.
- Quotes are rebuilt from trades, so the spread between trades is approximate.
- Orders are assumed too small to move the price, true for $10,000 in BTC but not for large orders.
- A better volatility forecast helps with position sizing and risk; this project does not show it can be turned into profit on its own.

MIT licence. Not investment advice.
