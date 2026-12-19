"""Clean-room technical dip-detection engine for Indian equities.

Implements pure-Python mathematical indicators avoiding legacy pandas-ta:
1. Daily and weekly Wilder's RSI(14) with pullback-curl detector (30-42 zone + upward curl).
2. 14-day Wilder ATR for volatility-based trailing stop-loss (2.0 * ATR).
3. 50-DMA and 200-DMA long-term trend structure.
4. Guppy Multiple Moving Average (GMMA): 6 short (3-15) vs 6 long (30-60) EMAs.
5. Heikin-Ashi candlestick swing filter (bullish green reversal bar).
6. 52-week drawdown from trailing 252-day peak.
7. 20-day rolling delivery percentage accumulation check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


# ── Mathematical Indicators ──────────────────────────────────────────────────


def calculate_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Wilder's smoothed Relative Strength Index (RSI).

    Args:
        close: Closing price series.
        period: RSI period (standard: 14).

    Returns:
        Series of RSI values [0.0, 100.0].
    """
    c_num = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = c_num.notna()
    valid_pos = np.flatnonzero(valid_mask.to_numpy())
    # Validate the REAL non-null bar count BEFORE computing indicators so padded
    # series or long interior NaN gaps cannot synthesize flat zero-delta bars.
    if len(valid_pos) < period + 1:
        return pd.Series(np.nan, index=close.index, dtype=float)
    clean_close = c_num.iloc[valid_pos].reset_index(drop=True)

    delta = clean_close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # First average is simple mean
    avg_gain = np.zeros(len(clean_close))
    avg_loss = np.zeros(len(clean_close))

    avg_gain[period] = gain.iloc[1 : period + 1].mean()
    avg_loss[period] = loss.iloc[1 : period + 1].mean()

    # Wilder exponential smoothing: (prev * (period - 1) + current) / period
    for i in range(period + 1, len(clean_close)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss.iloc[i]) / period

    rsi = np.zeros(len(clean_close))
    rsi[:period] = np.nan

    for i in range(period, len(clean_close)):
        gl = avg_loss[i]
        gg = avg_gain[i]
        if gl == 0.0 and gg == 0.0:
            rsi[i] = 50.0
        elif gl == 0.0:
            rsi[i] = 100.0
        elif gg == 0.0:
            rsi[i] = 0.0
        else:
            rs = gg / gl
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    out = pd.Series(np.nan, index=close.index, dtype=float)
    out.iloc[valid_pos] = rsi
    return out


def calculate_wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calculate 14-day Wilder's Average True Range (ATR).

    TR = max(High - Low, abs(High - PrevClose), abs(Low - PrevClose))
    ATR = Wilder EMA of TR.
    """
    h_num = pd.to_numeric(high, errors="coerce").replace([np.inf, -np.inf], np.nan)
    l_num = pd.to_numeric(low, errors="coerce").replace([np.inf, -np.inf], np.nan)
    c_num = pd.to_numeric(close, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = h_num.notna() & l_num.notna() & c_num.notna()
    valid_pos = np.flatnonzero(valid_mask.to_numpy())
    # Validate the REAL non-null OHLC bar count without ffill — NaN-padded
    # highs/lows or long interior gaps must not synthesize zero-range flat bars.
    if len(valid_pos) < period + 1:
        return pd.Series(np.nan, index=close.index, dtype=float)
    clean_high = h_num.iloc[valid_pos].reset_index(drop=True)
    clean_low = l_num.iloc[valid_pos].reset_index(drop=True)
    clean_close = c_num.iloc[valid_pos].reset_index(drop=True)

    prev_close = clean_close.shift(1)
    tr1 = clean_high - clean_low
    tr2 = (clean_high - prev_close).abs()
    tr3 = (clean_low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = np.zeros(len(clean_close))
    atr[:period] = np.nan
    atr[period] = tr.iloc[1 : period + 1].mean()

    for i in range(period + 1, len(clean_close)):
        atr[i] = (atr[i - 1] * (period - 1) + tr.iloc[i]) / period

    out = pd.Series(np.nan, index=close.index, dtype=float)
    out.iloc[valid_pos] = atr
    return out


def resample_weekly_close(df: pd.DataFrame, close: pd.Series) -> pd.Series:
    """Resample daily close prices to weekly (W-FRI) or 5-bar fallback."""
    cols = {c.upper(): c for c in df.columns}
    for date_col in ("DATE", "TIMESTAMP", "DATETIME"):
        if date_col in cols:
            dt = pd.to_datetime(df[cols[date_col]], errors="coerce")
            tmp = pd.DataFrame({"dt": dt.values, "close": close.values}).dropna(subset=["dt", "close"])
            if not tmp.empty:
                tmp = tmp.sort_values("dt")
                return tmp.set_index("dt")["close"].resample("W-FRI").last().dropna()

    if isinstance(df.index, pd.DatetimeIndex):
        tmp_s = pd.Series(close.values, index=df.index).dropna().sort_index()
        if not tmp_s.empty:
            return tmp_s.resample("W-FRI").last().dropna()

    valid_close = close.dropna()
    if valid_close.empty:
        return pd.Series(dtype=float)
    groups = np.arange(len(valid_close)) // 5
    return valid_close.groupby(groups).last().dropna()


def calculate_gmma(
    close: pd.Series,
    short_periods: tuple[int, ...] = (3, 5, 8, 10, 12, 15),
    long_periods: tuple[int, ...] = (30, 35, 40, 45, 50, 60),
) -> dict[str, pd.DataFrame]:
    """Calculate Guppy Multiple Moving Average (GMMA) short and long ribbons.

    Returns:
        dict with keys:
            'short': DataFrame of EMAs (spans 3, 5, 8, 10, 12, 15)
            'long': DataFrame of EMAs (spans 30, 35, 40, 45, 50, 60)
    """
    short_df = pd.DataFrame(index=close.index)
    for p in short_periods:
        short_df[f"EMA_{p}"] = close.ewm(span=p, adjust=False).mean()

    long_df = pd.DataFrame(index=close.index)
    for p in long_periods:
        long_df[f"EMA_{p}"] = close.ewm(span=p, adjust=False).mean()

    return {"short": short_df, "long": long_df}


def calculate_heikin_ashi(
    open_p: pd.Series,
    high_p: pd.Series,
    low_p: pd.Series,
    close_p: pd.Series,
) -> pd.DataFrame:
    """Calculate Heikin-Ashi candlestick OHLC series."""
    n = len(close_p)
    if n == 0:
        return pd.DataFrame(columns=["HA_Open", "HA_High", "HA_Low", "HA_Close"])

    ha_close = (open_p + high_p + low_p + close_p) / 4.0
    ha_open = np.zeros(n)
    ha_open[0] = (open_p.iloc[0] + close_p.iloc[0]) / 2.0

    for i in range(1, n):
        ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2.0

    ha_open_s = pd.Series(ha_open, index=close_p.index)
    ha_high = pd.concat([high_p, ha_open_s, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([low_p, ha_open_s, ha_close], axis=1).min(axis=1)

    return pd.DataFrame(
        {
            "HA_Open": ha_open_s,
            "HA_High": ha_high,
            "HA_Low": ha_low,
            "HA_Close": ha_close,
        },
        index=close_p.index,
    )


# ── Dip Candidate Analysis Model ─────────────────────────────────────────────


@dataclass
class DipScanResult:
    """Detailed evaluation result for a stock's technical dip setup."""

    symbol: str
    is_valid_dip: bool
    last_price: float
    rsi_14: float
    rsi_pullback_curl: bool
    atr_14: float
    dma_50: float
    dma_200: float
    above_200_dma: bool
    near_support: bool
    gmma_trend_bullish: bool
    ha_bullish: bool
    drawdown_52w_pct: float
    delivery_pct: float
    delivery_above_avg: bool
    suggested_entry: float
    suggested_stop_loss: float
    suggested_target: float
    risk_reward_ratio: float
    reasons: list[str] = field(default_factory=list)
    weekly_rsi_14: float | None = None
    weekly_rsi_pullback_curl: bool = False


class TechnicalDipScanner:
    """Deterministic technical scanner evaluating dip setups for CNC delivery."""

    def __init__(
        self,
        rsi_min: float = 30.0,
        rsi_max: float = 42.0,
        lookback_bars: int = 5,
        atr_multiplier_stop: float = 2.0,
        target_risk_reward: float = 2.5,
        drawdown_range: tuple[float, float] = (-15.0, -5.0),
        require_near_support: bool = True,
        require_ha_bullish: bool = False,
        require_weekly_rsi: bool = False,
    ) -> None:
        self.rsi_min = rsi_min
        self.rsi_max = rsi_max
        self.lookback_bars = lookback_bars
        self.atr_multiplier_stop = atr_multiplier_stop
        self.target_risk_reward = target_risk_reward
        self.drawdown_range = drawdown_range
        self.require_near_support = require_near_support
        self.require_ha_bullish = require_ha_bullish
        self.require_weekly_rsi = require_weekly_rsi

    def check_rsi_pullback_curl(self, rsi: pd.Series) -> tuple[bool, str]:
        """Detect if RSI was recently in the dip zone [30, 42] and is now curling upward."""
        num_rsi = pd.to_numeric(rsi, errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid_pos = np.flatnonzero(num_rsi.notna().to_numpy())
        if len(valid_pos) < 3:
            return False, "Insufficient RSI history"

        # Trim only trailing NaNs up to the last valid RSI observation, then verify
        # continuity in the lookback tail so long interior gaps cannot bridge a
        # pre-gap dip value directly to a post-gap bounce bar.
        trimmed_rsi = num_rsi.iloc[: int(valid_pos[-1]) + 1]
        tail_window = trimmed_rsi.iloc[-self.lookback_bars :]
        if int(tail_window.notna().sum()) < 2 or int(tail_window.isna().sum()) > 2:
            return False, "Insufficient recent RSI continuity (gap in lookback window)"
        if len(trimmed_rsi) >= 2 and pd.isna(trimmed_rsi.iloc[-2]):
            return False, "Insufficient recent RSI continuity (missing prior bar)"

        valid_rsi = trimmed_rsi.dropna()
        recent_rsi = valid_rsi.iloc[-self.lookback_bars :]
        in_zone = bool(((recent_rsi >= self.rsi_min) & (recent_rsi <= self.rsi_max)).any())

        curr_rsi = float(valid_rsi.iloc[-1])
        prev_rsi = float(valid_rsi.iloc[-2])
        curling_up = curr_rsi > prev_rsi

        if in_zone and curling_up:
            return True, f"RSI({curr_rsi:.1f}) curling up from dip zone [{self.rsi_min}, {self.rsi_max}]"
        elif not in_zone:
            return False, f"RSI({curr_rsi:.1f}) not in dip zone [{self.rsi_min}, {self.rsi_max}] in last {self.lookback_bars} bars"
        else:
            return False, f"RSI({curr_rsi:.1f}) still falling (no upward curl confirmation)"

    def check_gmma_trend(self, gmma: dict[str, pd.DataFrame]) -> tuple[bool, str]:
        """Verify long-term investor GMMA ribbon is bullish and sloping upward."""
        long_df = gmma["long"]
        if long_df.empty or "EMA_30" not in long_df.columns or "EMA_60" not in long_df.columns:
            return False, "Empty GMMA series"

        ema30_valid = long_df["EMA_30"].dropna()
        ema60_valid = long_df["EMA_60"].dropna()
        if ema30_valid.empty or ema60_valid.empty:
            return False, "Empty GMMA series"

        ema30_now = float(ema30_valid.iloc[-1])
        ema60_now = float(ema60_valid.iloc[-1])
        above_long = ema30_now > ema60_now
        slope_up = ema60_now > float(ema60_valid.iloc[-5]) if len(ema60_valid) >= 5 else True
        is_bullish = bool(above_long and slope_up)

        if is_bullish:
            desc = "GMMA investor ribbon bullish (EMA30 > EMA60 and EMA60 rising)"
        elif not above_long:
            desc = "GMMA investor ribbon bearish (EMA30 <= EMA60)"
        else:
            desc = "GMMA investor ribbon bearish (EMA60 sloping downward)"
        return is_bullish, desc

    def evaluate(self, df: pd.DataFrame, symbol: str) -> DipScanResult:
        """Evaluate a historical OHLCV + Delivery DataFrame for a CNC dip setup.

        Expected DataFrame columns (case-insensitive):
        OPEN, HIGH, LOW, CLOSE, VOLUME, and optionally DELIV_PER.
        """
        clean_symbol = symbol.strip().upper()
        cols = {c.upper(): c for c in df.columns}

        raw_close = pd.to_numeric(df[cols["CLOSE"]], errors="coerce").replace([np.inf, -np.inf], np.nan)
        raw_high = pd.to_numeric(df[cols["HIGH"]], errors="coerce").replace([np.inf, -np.inf], np.nan)
        raw_low = pd.to_numeric(df[cols["LOW"]], errors="coerce").replace([np.inf, -np.inf], np.nan)
        raw_open = pd.to_numeric(df[cols["OPEN"]], errors="coerce").replace([np.inf, -np.inf], np.nan)

        raw_valid_ohlc = raw_close.notna() & raw_high.notna() & raw_low.notna() & raw_open.notna()
        valid_positions = np.flatnonzero(raw_valid_ohlc.to_numpy())
        real_bars = len(valid_positions)

        if real_bars > 0:
            first_pos = int(valid_positions[0])
            last_pos = int(valid_positions[-1])
            df_span = df.iloc[first_pos : last_pos + 1]
            span_valid_mask = raw_valid_ohlc.iloc[first_pos : last_pos + 1]
            raw_close_span = raw_close.iloc[first_pos : last_pos + 1]
            raw_high_span = raw_high.iloc[first_pos : last_pos + 1]
            raw_low_span = raw_low.iloc[first_pos : last_pos + 1]
            raw_open_span = raw_open.iloc[first_pos : last_pos + 1]
        else:
            df_span = df.iloc[0:0]
            span_valid_mask = raw_valid_ohlc.iloc[0:0]
            raw_close_span = raw_close.iloc[0:0]
            raw_high_span = raw_high.iloc[0:0]
            raw_low_span = raw_low.iloc[0:0]
            raw_open_span = raw_open.iloc[0:0]

        close_real = raw_close_span[span_valid_mask]
        high_real = raw_high_span[span_valid_mask]
        low_real = raw_low_span[span_valid_mask]
        open_real = raw_open_span[span_valid_mask]
        df_real = df_span.loc[span_valid_mask]

        if real_bars < 30 or float(close_real.iloc[-1]) <= 0:
            return DipScanResult(
                symbol=clean_symbol,
                is_valid_dip=False,
                last_price=float(close_real.iloc[-1]) if real_bars else 0.0,
                rsi_14=0.0,
                rsi_pullback_curl=False,
                atr_14=0.0,
                dma_50=0.0,
                dma_200=0.0,
                above_200_dma=False,
                near_support=False,
                gmma_trend_bullish=False,
                ha_bullish=False,
                drawdown_52w_pct=0.0,
                delivery_pct=0.0,
                delivery_above_avg=False,
                suggested_entry=0.0,
                suggested_stop_loss=0.0,
                suggested_target=0.0,
                risk_reward_ratio=0.0,
                reasons=["Insufficient historical bars (< 30) for reliable indicators"],
            )

        interior_missing = len(span_valid_mask) - real_bars
        max_consecutive_missing = 0
        if interior_missing > 0:
            cur_run = 0
            for is_ok in span_valid_mask.to_numpy():
                if not is_ok:
                    cur_run += 1
                    if cur_run > max_consecutive_missing:
                        max_consecutive_missing = cur_run
                else:
                    cur_run = 0
        gap_ok = (max_consecutive_missing <= 5) and (interior_missing / len(span_valid_mask) <= 0.2)

        last_price = float(close_real.iloc[-1])

        # 1. Daily & Weekly RSI(14) & Pullback-Curl
        rsi_series = calculate_wilder_rsi(raw_close_span, period=14)
        valid_rsi = rsi_series.dropna()
        current_rsi = float(valid_rsi.iloc[-1]) if not valid_rsi.empty else 50.0
        rsi_ok, rsi_msg = self.check_rsi_pullback_curl(rsi_series)

        weekly_close = resample_weekly_close(df_real, close_real)
        weekly_rsi_series = calculate_wilder_rsi(weekly_close, period=14)
        weekly_valid = weekly_rsi_series.dropna()
        weekly_rsi_val = round(float(weekly_valid.iloc[-1]), 2) if not weekly_valid.empty else None
        if not weekly_valid.empty:
            weekly_rsi_ok, weekly_rsi_msg = self.check_rsi_pullback_curl(weekly_rsi_series)
        else:
            weekly_rsi_ok = False
            weekly_rsi_msg = "Insufficient weekly history for weekly RSI(14)"

        # 2. Wilder ATR(14)
        atr_series = calculate_wilder_atr(raw_high_span, raw_low_span, raw_close_span, period=14)
        valid_atr = atr_series.dropna()
        current_atr = float(valid_atr.iloc[-1]) if not valid_atr.empty else (last_price * 0.02)

        # 3. Moving Averages (50 & 200 DMA) with NaN / zero guards
        dma_50_raw = close_real.rolling(50, min_periods=20).mean().iloc[-1]
        dma_50 = float(dma_50_raw) if not pd.isna(dma_50_raw) else 0.0
        dma_200_raw = close_real.rolling(200, min_periods=50).mean().iloc[-1]
        has_dma_200 = not pd.isna(dma_200_raw) and float(dma_200_raw) > 0
        dma_200 = float(dma_200_raw) if has_dma_200 else 0.0
        above_200_dma = bool(last_price >= (dma_200 * 0.97)) if has_dma_200 else False

        near_dma_50 = (dma_50 > 0) and (abs(last_price - dma_50) / dma_50 <= 0.05)
        near_dma_200 = has_dma_200 and (abs(last_price - dma_200) / dma_200 <= 0.05)
        near_support = bool(near_dma_50 or near_dma_200)

        # 4. GMMA Ribbons
        gmma = calculate_gmma(close_real)
        gmma_ok, gmma_msg = self.check_gmma_trend(gmma)

        # 5. Heikin-Ashi
        ha_df = calculate_heikin_ashi(open_real, high_real, low_real, close_real)
        ha_close_last = ha_df["HA_Close"].iloc[-1]
        ha_open_last = ha_df["HA_Open"].iloc[-1]
        ha_bullish = bool(ha_close_last >= ha_open_last)

        # 6. 52-Week Drawdown
        high_52w_raw = high_real.rolling(min(len(high_real), 252), min_periods=1).max().iloc[-1]
        if pd.isna(high_52w_raw) or float(high_52w_raw) <= 0:
            drawdown_52w_pct = 0.0
        else:
            high_52w = float(high_52w_raw)
            drawdown_52w_pct = round(((last_price - high_52w) / high_52w) * 100.0, 2)

        # 7. Delivery % Check (must meet or exceed 20-day rolling average; no >=40% bypass)
        delivery_col = cols.get("DELIV_PER")
        if delivery_col and delivery_col in df_real:
            deliv_s = pd.to_numeric(df_real[delivery_col], errors="coerce")
            if deliv_s.dropna().empty:
                current_deliv = 0.0
                deliv_ok = True
            elif pd.isna(deliv_s.iloc[-1]):
                current_deliv = 0.0
                deliv_ok = False
            else:
                current_deliv = float(deliv_s.iloc[-1])
                avg_deliv_20 = float(deliv_s.rolling(20, min_periods=1).mean().iloc[-1])
                deliv_ok = bool(current_deliv >= avg_deliv_20)
        else:
            current_deliv = 0.0
            deliv_ok = True  # Neutral if delivery data not available (e.g. backtesting feed)

        # Geometry for GTT:
        suggested_entry = round(last_price, 2)
        suggested_stop_loss = round(max(0.05, suggested_entry - (self.atr_multiplier_stop * current_atr)), 2)
        risk_per_share = suggested_entry - suggested_stop_loss
        suggested_target = round(suggested_entry + (self.target_risk_reward * risk_per_share), 2)
        rr_ratio = round((suggested_target - suggested_entry) / max(0.01, risk_per_share), 2)

        reasons = []
        if rsi_ok:
            reasons.append(rsi_msg)
        else:
            reasons.append(f"RSI reject: {rsi_msg}")

        if weekly_rsi_val is not None:
            reasons.append(f"Weekly RSI(14): {weekly_rsi_val:.1f} ({weekly_rsi_msg})")

        if not has_dma_200:
            reasons.append("200-DMA unavailable (< 50 bars); relying on GMMA trend ribbon")
        elif last_price >= dma_200:
            reasons.append(f"Price ₹{last_price} in long-term uptrend (>=200-DMA ₹{dma_200:.1f})")
        elif above_200_dma:
            reasons.append(f"Price ₹{last_price} holding near 200-DMA support (within 3% of ₹{dma_200:.1f})")
        else:
            reasons.append(f"Price ₹{last_price} broken >3% below 200-DMA ₹{dma_200:.1f}")

        if not near_support:
            reasons.append(f"Price ₹{last_price} not within 5% of 50-DMA/200-DMA support")

        reasons.append(gmma_msg)

        if ha_bullish:
            reasons.append("Heikin-Ashi green confirmation bar")
        else:
            reasons.append("Heikin-Ashi still red/bearish")

        dd_low, dd_high = min(self.drawdown_range), max(self.drawdown_range)
        if not (dd_low <= drawdown_52w_pct <= dd_high):
            reasons.append(
                f"52W drawdown {drawdown_52w_pct:.1f}% outside target range [{dd_low:.1f}%, {dd_high:.1f}%]"
            )

        if delivery_col and delivery_col in df_real and not deliv_s.dropna().empty:
            if deliv_ok:
                reasons.append(f"Delivery {current_deliv:.1f}% satisfies 20-day accumulation threshold")
            else:
                reasons.append(f"Delivery {current_deliv:.1f}% below 20-day average accumulation threshold")

        if not gap_ok:
            reasons.append(
                f"Data gap reject: {max_consecutive_missing} consecutive missing OHLC bars "
                f"({interior_missing} total interior NaNs)"
            )

        # Master dip validation rule (Gate 3)
        uptrend_ok = (above_200_dma and gmma_ok) if has_dma_200 else gmma_ok
        is_valid = bool(
            gap_ok
            and rsi_ok
            and (not self.require_weekly_rsi or weekly_rsi_ok)
            and uptrend_ok
            and (not self.require_near_support or near_support)
            and (not self.require_ha_bullish or ha_bullish)
            and deliv_ok
            and dd_low <= drawdown_52w_pct <= dd_high
        )

        return DipScanResult(
            symbol=clean_symbol,
            is_valid_dip=is_valid,
            last_price=last_price,
            rsi_14=round(current_rsi, 2),
            rsi_pullback_curl=rsi_ok,
            atr_14=round(current_atr, 2),
            dma_50=round(dma_50, 2),
            dma_200=round(dma_200, 2),
            above_200_dma=above_200_dma,
            near_support=near_support,
            gmma_trend_bullish=gmma_ok,
            ha_bullish=ha_bullish,
            drawdown_52w_pct=drawdown_52w_pct,
            delivery_pct=round(current_deliv, 2),
            delivery_above_avg=deliv_ok,
            suggested_entry=suggested_entry,
            suggested_stop_loss=suggested_stop_loss,
            suggested_target=suggested_target,
            risk_reward_ratio=rr_ratio,
            reasons=reasons,
            weekly_rsi_14=weekly_rsi_val,
            weekly_rsi_pullback_curl=weekly_rsi_ok,
        )
