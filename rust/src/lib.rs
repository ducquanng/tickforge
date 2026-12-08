//! Rust core of tickforge: bar aggregation (`bars`) and the backtest engine
//! (`engine`). The `python` feature exposes both to Python as `tickforge._core`.

pub mod bars;
pub mod engine;

#[cfg(feature = "python")]
mod py {
    use crate::{bars, engine};
    use numpy::{IntoPyArray, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn err(e: String) -> PyErr {
        PyValueError::new_err(e)
    }

    /// Aggregate trades into fixed-interval bars. Returns a dict of numpy arrays.
    #[pyfunction]
    fn build_bars<'py>(
        py: Python<'py>,
        ts: PyReadonlyArray1<'py, i64>,
        price: PyReadonlyArray1<'py, f64>,
        qty: PyReadonlyArray1<'py, f64>,
        buyer_maker: PyReadonlyArray1<'py, bool>,
        interval: i64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = bars::build_bars(
            ts.as_slice()?,
            price.as_slice()?,
            qty.as_slice()?,
            buyer_maker.as_slice()?,
            interval,
        )
        .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("open_ts", b.open_ts.into_pyarray(py))?;
        d.set_item("close_ts", b.close_ts.into_pyarray(py))?;
        d.set_item("open", b.open.into_pyarray(py))?;
        d.set_item("high", b.high.into_pyarray(py))?;
        d.set_item("low", b.low.into_pyarray(py))?;
        d.set_item("close", b.close.into_pyarray(py))?;
        d.set_item("volume", b.volume.into_pyarray(py))?;
        d.set_item("dollar", b.dollar.into_pyarray(py))?;
        d.set_item("buy_volume", b.buy_volume.into_pyarray(py))?;
        d.set_item("n_trades", b.n_trades.into_pyarray(py))?;
        Ok(d)
    }

    /// Replay the trade tape against a stream of target positions.
    #[pyfunction]
    #[pyo3(signature = (trade_ts, trade_price, buyer_maker, order_ts, target, *, latency=0, taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0, tick_size=0.01, initial_cash=0.0, maker=false))]
    #[allow(clippy::too_many_arguments)]
    fn run_backtest<'py>(
        py: Python<'py>,
        trade_ts: PyReadonlyArray1<'py, i64>,
        trade_price: PyReadonlyArray1<'py, f64>,
        buyer_maker: PyReadonlyArray1<'py, bool>,
        order_ts: PyReadonlyArray1<'py, i64>,
        target: PyReadonlyArray1<'py, f64>,
        latency: i64,
        taker_fee_bps: f64,
        maker_fee_bps: f64,
        slippage_bps: f64,
        tick_size: f64,
        initial_cash: f64,
        maker: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let p = engine::Params {
            latency,
            taker_fee_bps,
            maker_fee_bps,
            slippage_bps,
            tick_size,
            initial_cash,
            maker,
        };
        let o = engine::run(
            trade_ts.as_slice()?,
            trade_price.as_slice()?,
            buyer_maker.as_slice()?,
            order_ts.as_slice()?,
            target.as_slice()?,
            p,
        )
        .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("equity", o.equity.into_pyarray(py))?;
        d.set_item("position", o.position.into_pyarray(py))?;
        d.set_item("fill_ts", o.fill_ts.into_pyarray(py))?;
        d.set_item("fill_price", o.fill_price.into_pyarray(py))?;
        d.set_item("fill_qty", o.fill_qty.into_pyarray(py))?;
        d.set_item("fill_fee", o.fill_fee.into_pyarray(py))?;
        d.set_item("final_equity", o.final_equity)?;
        d.set_item("total_fees", o.total_fees)?;
        d.set_item("n_cancelled", o.n_cancelled)?;
        Ok(d)
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(build_bars, m)?)?;
        m.add_function(wrap_pyfunction!(run_backtest, m)?)?;
        Ok(())
    }
}
