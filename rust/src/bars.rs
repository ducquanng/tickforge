//! Turn a stream of trades into fixed-interval bars.
//!
//! Each bar carries OHLC, volume, dollar volume, the volume bought by
//! aggressive buyers (for order-flow features) and the trade count.
//!
//! `close_ts` is the first moment the bar is fully known. The bar that is
//! still forming when the input ends is dropped, so adding more trades later
//! never changes a bar that was already returned.

#[derive(Debug, Default, Clone)]
pub struct Bars {
    pub open_ts: Vec<i64>,
    pub close_ts: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub dollar: Vec<f64>,
    pub buy_volume: Vec<f64>,
    pub n_trades: Vec<i64>,
}

impl Bars {
    pub fn len(&self) -> usize {
        self.close.len()
    }

    pub fn is_empty(&self) -> bool {
        self.close.is_empty()
    }

    fn push(&mut self, bar: &Bar, open_ts: i64, close_ts: i64) {
        self.open_ts.push(open_ts);
        self.close_ts.push(close_ts);
        self.open.push(bar.open);
        self.high.push(bar.high);
        self.low.push(bar.low);
        self.close.push(bar.close);
        self.volume.push(bar.volume);
        self.dollar.push(bar.dollar);
        self.buy_volume.push(bar.buy_volume);
        self.n_trades.push(bar.n_trades);
    }
}

/// The bar currently being filled.
struct Bar {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    dollar: f64,
    buy_volume: f64,
    n_trades: i64,
}

impl Bar {
    fn new(price: f64) -> Self {
        Bar {
            open: price,
            high: price,
            low: price,
            close: price,
            volume: 0.0,
            dollar: 0.0,
            buy_volume: 0.0,
            n_trades: 0,
        }
    }

    fn add(&mut self, price: f64, qty: f64, buyer_maker: bool) {
        self.high = self.high.max(price);
        self.low = self.low.min(price);
        self.close = price;
        self.volume += qty;
        self.dollar += price * qty;
        if !buyer_maker {
            // The seller was resting, so the buyer was the aggressor.
            self.buy_volume += qty;
        }
        self.n_trades += 1;
    }
}

/// Aggregate time-ordered trades into bars of `interval` (same unit as `ts`).
///
/// Bars are aligned to multiples of the interval. An interval with no trades
/// produces no bar; the caller fills gaps if it needs a regular grid.
pub fn build_bars(
    ts: &[i64],
    price: &[f64],
    qty: &[f64],
    buyer_maker: &[bool],
    interval: i64,
) -> Result<Bars, String> {
    let n = ts.len();
    if price.len() != n || qty.len() != n || buyer_maker.len() != n {
        return Err("input arrays must have equal length".into());
    }
    if interval <= 0 {
        return Err("interval must be positive".into());
    }
    let mut out = Bars::default();
    let mut current: Option<(i64, Bar)> = None; // (bucket number, bar)
    for k in 0..n {
        if k > 0 && ts[k] < ts[k - 1] {
            return Err(format!("timestamps not sorted at index {k}"));
        }
        let bucket = ts[k].div_euclid(interval);
        if let Some((b, bar)) = &current
            && *b != bucket
        {
            out.push(bar, b * interval, (b + 1) * interval);
            current = None;
        }
        current
            .get_or_insert_with(|| (bucket, Bar::new(price[k])))
            .1
            .add(price[k], qty[k], buyer_maker[k]);
    }
    // The bar still forming at the end of the input is dropped on purpose.
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Vec<i64>, Vec<f64>, Vec<f64>, Vec<bool>) {
        (
            vec![0, 10, 999, 1000, 1500, 3000, 3001],
            vec![100.0, 101.0, 99.0, 100.0, 102.0, 103.0, 104.0],
            vec![1.0, 2.0, 1.0, 1.0, 1.0, 5.0, 1.0],
            vec![false, true, false, false, true, false, false],
        )
    }

    #[test]
    fn ohlcv_and_order_flow() {
        let (t, p, q, m) = sample();
        let b = build_bars(&t, &p, &q, &m, 1000).unwrap();
        // Buckets 0 and 1 are complete; bucket 3 is still forming and dropped.
        assert_eq!(b.len(), 2);
        assert_eq!(b.open_ts, vec![0, 1000]);
        assert_eq!(b.close_ts, vec![1000, 2000]);
        assert_eq!(
            (b.open[0], b.high[0], b.low[0], b.close[0]),
            (100.0, 101.0, 99.0, 99.0)
        );
        assert_eq!(b.volume[0], 4.0);
        assert_eq!(b.buy_volume[0], 2.0);
        assert_eq!(b.n_trades, vec![3, 2]);
        assert!((b.dollar[0] - (100.0 + 202.0 + 99.0)).abs() < 1e-9);
    }

    #[test]
    fn adding_trades_never_rewrites_returned_bars() {
        let (t, p, q, m) = sample();
        let full = build_bars(&t, &p, &q, &m, 1000).unwrap();
        for cut in 1..t.len() {
            let part = build_bars(&t[..cut], &p[..cut], &q[..cut], &m[..cut], 1000).unwrap();
            let k = part.len();
            assert_eq!(part.close[..], full.close[..k]);
            assert_eq!(part.close_ts[..], full.close_ts[..k]);
            assert_eq!(part.volume[..], full.volume[..k]);
        }
    }

    #[test]
    fn rejects_bad_input() {
        assert!(build_bars(&[2, 1], &[1.0, 1.0], &[1.0, 1.0], &[true, true], 10).is_err());
        assert!(build_bars(&[1], &[1.0], &[1.0], &[true], 0).is_err());
        assert!(build_bars(&[1], &[1.0, 2.0], &[1.0], &[true], 10).is_err());
    }
}
