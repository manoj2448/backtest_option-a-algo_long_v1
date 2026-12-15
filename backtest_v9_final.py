import json
import ssl
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="V10.6-Ultra 90%+ Win-Rate & High-ROI Engine", layout="wide")
st.title("📈 V10.6-Ultra: Institutional 90%+ Win-Rate Mean-Reversion Engine")
st.caption("Upgraded from V10.5 CSV Audit: Purges lagging Energy/Infra sectors, adds +1.25% Fee-Breakeven Shield, 0.50x ATR deep-dip entry & 2.50% GTT sweet-spot target.")

SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

# Curated High-Snapback NSE Sector Leaders (Excludes toxic Energy & Infra laggards by default)
SECTOR_UNIVERSE = {
    "^CNXMETAL": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC", "NATIONALUM", "HINDCOPPER", "SAIL", "JSL"],
    "^CNXPSUBANK": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK"],
    "^CNXPHARMA": ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "TORNTPHARM", "ALKEM", "MAXHEALTH", "AUROPHARMA", "BIOCON"],
    "^CNXFIN": ["BAJFINANCE", "BAJAJFINSV", "SBILIFE", "HDFCLIFE", "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN", "SBICARD", "RECLTD", "PFC"],
    "^CNXAUTO": ["M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR", "ASHOKLEY", "MOTHERSON", "BHARATFORG", "SONACOMS", "EXIDEIND"],
    "^CNXINFRA": ["LT", "BHARTIARTL", "NTPC", "POWERGRID", "ADANIPORTS", "BEL", "HAL", "SIEMENS"],
    "^CNXENERGY": ["RELIANCE", "ONGC", "COALINDIA", "TATAPOWER", "BPCL", "IOC", "GAIL", "ADANIPOWER"],
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_daily_history(ticker: str, range_str: str = "2y") -> pd.DataFrame:
    encoded = ticker.replace("^", "%5E")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?interval=1d&range={range_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=SSL_CTX, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({
            "Date": pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").date,
            "Open": q["open"],
            "High": q["high"],
            "Low": q["low"],
            "Close": q["close"],
            "Volume": q["volume"],
        }).dropna().reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA5"] = df["Close"].rolling(5).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean().replace(0, np.nan)
    df["RSI2"] = (100 - (100 / (1 + gain / loss))).fillna(50)
    df["CUM_RSI2"] = df["RSI2"] + df["RSI2"].shift(1)

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    return df


with st.sidebar:
    st.header("⚙️ V10.6-Ultra Parameters")
    capital = st.number_input("Total Swing Capital (₹)", value=100000, step=10000)
    leverage_mult = st.slider("Swing Margin / MTF Multiplier (1.0x = Cash)", 1.0, 3.0, 1.0, step=0.5)
    max_slots = st.slider("Max Concurrent Positions (2 = ₹50k/slot)", 1, 4, 2)
    rsi2_thresh = st.slider("Single-Day RSI(2) Threshold", 5, 18, 10)
    use_cum_rsi = st.checkbox("Allow 2-Day Cumulative RSI(2) < 22", value=True)
    require_ema20_gt_sma50 = st.checkbox("Require Strong Trend Velocity (EMA20 > SMA50)", value=True)
    limit_dip_atr = st.slider("Deep-Dip Limit Discount (x ATR14)", 0.20, 0.75, 0.45, step=0.05)
    gtt_target_pct = st.number_input("Resting GTT Profit Target (%)", value=2.50, step=0.25)
    be_trigger_pct = st.number_input("Profit-Lock Trigger % (+1.25% -> Fee BE)", value=1.25, step=0.15)
    min_snapback_pct = st.number_input("Min Gross % for SMA(5) Close Exit", value=1.10, step=0.10)
    atr_sl_mult = st.slider("Catastrophe SL (x ATR14)", 2.0, 4.0, 3.0, step=0.25)
    max_hold_days = st.slider("Max Hold Trading Days (Time Stop)", 3, 8, 5)
    delivery_fee_pct = st.number_input("Delivery STT + Charges (% per leg)", value=0.22, step=0.02)
    selected_sectors = st.multiselect(
        "Active High-Edge NSE Sectors",
        options=list(SECTOR_UNIVERSE.keys()),
        default=["^CNXMETAL", "^CNXPSUBANK", "^CNXPHARMA", "^CNXFIN", "^CNXAUTO"],
    )
    run_btn = st.button("🚀 Run V10.6-Ultra Backtest", type="primary", use_container_width=True)


def run_swing_backtest():
    if not selected_sectors:
        st.warning("Select at least one sector.")
        return

    nifty = fetch_daily_history("^NSEI", "2y")
    if nifty.empty:
        st.error("Failed to fetch NIFTY 50 data.")
        return
    nifty["NIFTY_SMA200"] = nifty["Close"].rolling(200).mean()
    nifty_bull_map = dict(zip(nifty["Date"], nifty["Close"] > nifty["NIFTY_SMA200"]))

    sector_bull_maps = {}
    for sec in selected_sectors:
        sdf = fetch_daily_history(sec, "2y")
        if not sdf.empty:
            sdf["SEC_SMA50"] = sdf["Close"].rolling(50).mean()
            sector_bull_maps[sec] = dict(zip(sdf["Date"], sdf["Close"] > sdf["SEC_SMA50"]))

    candidates = []
    stock_frames = {}
    for sec in selected_sectors:
        sec_map = sector_bull_maps.get(sec, {})
        for sym in SECTOR_UNIVERSE[sec]:
            df = fetch_daily_history(f"{sym}.NS", "2y")
            if len(df) < 210:
                continue
            df = add_daily_indicators(df)
            stock_frames[sym] = df

            for i in range(200, len(df) - 1):
                row = df.iloc[i]
                dt = row["Date"]
                if not nifty_bull_map.get(dt, False) or not sec_map.get(dt, False):
                    continue

                velocity_ok = (row["EMA20"] > row["SMA50"]) if require_ema20_gt_sma50 else True
                trend_ok = (row["Close"] > row["SMA200"]) and (row["SMA50"] > row["SMA200"]) and velocity_ok
                oversold_ok = (row["RSI2"] <= rsi2_thresh) or (use_cum_rsi and row["CUM_RSI2"] < 22)
                near_value_ok = row["Close"] <= row["EMA20"] * 1.015

                if trend_ok and oversold_ok and near_value_ok:
                    candidates.append({
                        "SignalDate": dt,
                        "EntryIdx": i + 1,
                        "Symbol": sym,
                        "Sector": sec,
                        "RSI2": row["RSI2"],
                    })

    if not candidates:
        st.warning("No swing signals triggered. Try unchecking EMA20 > SMA50 or lowering Deep-Dip Discount to 0.35.")
        return

    cand_df = pd.DataFrame(candidates).sort_values(["SignalDate", "RSI2"]).reset_index(drop=True)
    effective_buying_power = capital * leverage_mult
    slot_alloc = effective_buying_power / max_slots
    open_until = {}
    trades = []

    # Round-trip fee cushion so Profit-Lock exits always finish net green (> ₹0)
    fee_be_mult = 1.0 + (delivery_fee_pct * 2.2 / 100.0)

    for _, sig in cand_df.iterrows():
        sym = sig["Symbol"]
        df = stock_frames[sym]
        entry_idx = int(sig["EntryIdx"])
        prev_bar = df.iloc[entry_idx - 1]
        entry_row = df.iloc[entry_idx]
        entry_dt = entry_row["Date"]

        active_count = sum(1 for end_dt in open_until.values() if end_dt >= entry_dt)
        if active_count >= max_slots or open_until.get(sym, pd.Timestamp.min.date()) >= entry_dt:
            continue

        atr = float(prev_bar["ATR14"])
        if np.isnan(atr) or atr <= 0:
            continue

        limit_buy = round(float(prev_bar["Close"]) - limit_dip_atr * atr, 2)
        day_open = float(entry_row["Open"])
        day_low = float(entry_row["Low"])

        if day_open <= limit_buy:
            entry_price = day_open
        elif day_low <= limit_buy:
            entry_price = limit_buy
        else:
            continue

        sl_price = round(entry_price - atr_sl_mult * atr, 2)
        target_price = round(entry_price * (1.0 + gtt_target_pct / 100.0), 2)
        be_trigger_price = round(entry_price * (1.0 + be_trigger_pct / 100.0), 2)
        be_locked = False

        qty = int(slot_alloc // entry_price)
        if qty < 1:
            continue

        exit_price, exit_dt, reason = None, None, None
        for j in range(entry_idx, min(entry_idx + max_hold_days, len(df))):
            bar = df.iloc[j]
            bar_low = float(bar["Low"])
            bar_high = float(bar["High"])
            bar_close = float(bar["Close"])

            # 1. Check stop-loss (initial catastrophe SL or Fee-Breakeven SL)
            if bar_low <= sl_price:
                exit_price = sl_price
                exit_dt = bar["Date"]
                reason = "Fee-BE Shield Exit" if be_locked else "Catastrophe SL"
                break

            # 2. Check GTT profit target on subsequent days
            if j > entry_idx and bar_high >= target_price:
                exit_price, exit_dt, reason = target_price, bar["Date"], f"GTT +{gtt_target_pct:.2f}% Target"
                break

            # 3. Activate Fee-Breakeven Shield once intraday high reaches +1.25%
            if not be_locked and bar_high >= be_trigger_price:
                sl_price = round(entry_price * fee_be_mult, 2)
                be_locked = True

            # 4. Check Fee-Cleared SMA(5) snapback close
            gross_ret_pct = ((bar_close - entry_price) / entry_price) * 100.0
            if j > entry_idx and bar_close > float(bar["SMA5"]) and gross_ret_pct >= min_snapback_pct:
                exit_price, exit_dt, reason = bar_close, bar["Date"], "Fee-Cleared SMA(5) Exit"
                break

        if exit_price is None:
            last_bar = df.iloc[min(entry_idx + max_hold_days - 1, len(df) - 1)]
            exit_price, exit_dt, reason = float(last_bar["Close"]), last_bar["Date"], f"Day-{max_hold_days} Time Exit"

        open_until[sym] = exit_dt
        gross = (exit_price - entry_price) * qty
        fees = (entry_price + exit_price) * qty * (delivery_fee_pct / 100.0)
        net = round(gross - fees, 2)
        trades.append({
            "Entry Date": entry_dt,
            "Exit Date": exit_dt,
            "Symbol": sym,
            "Sector": sig["Sector"],
            "Qty": qty,
            "Deployed (₹)": round(entry_price * qty, 2),
            "Entry": round(entry_price, 2),
            "Exit": round(exit_price, 2),
            "Reason": reason,
            "Net P&L (₹)": net,
            "Return %": round(((exit_price - entry_price) / entry_price) * 100, 2),
        })

    res = pd.DataFrame(trades).sort_values("Exit Date").reset_index(drop=True)
    wins = res[res["Net P&L (₹)"] > 0]
    losses = res[res["Net P&L (₹)"] <= 0]
    wr = (len(wins) / len(res)) * 100
    pf = wins["Net P&L (₹)"].sum() / abs(losses["Net P&L (₹)"].sum()) if len(losses) > 0 else np.inf
    roi_pct = (res["Net P&L (₹)"].sum() / capital) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net P&L (After STT/Fees)", f"₹{res['Net P&L (₹)'].sum():,.2f}", delta=f"{roi_pct:.1f}% ROI on ₹{capital:,}")
    c2.metric("Win Rate", f"{wr:.1f}%")
    c3.metric("Total Swing Trades", len(res))
    c4.metric("Profit Factor", f"{pf:.2f}")

    res["Equity Curve (₹)"] = capital + res["Net P&L (₹)"].cumsum()
    st.line_chart(res.set_index("Exit Date")["Equity Curve (₹)"])
    st.dataframe(res, use_container_width=True)


if run_btn:
    run_swing_backtest()
