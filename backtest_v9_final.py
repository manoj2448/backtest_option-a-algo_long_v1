import json
import ssl
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="V11-Swing: 3-Month 60% ROI Target Engine", layout="wide")
st.title("🚀 V11-Swing: 3-Month 60% ROI High-Velocity Mean-Reversion Engine")
st.caption("Calibrated for +60% ROI in 90 Days using V10.4's Limit-Dip + 2.50% GTT edge, dynamic equity compounding, MTF margin scaling & MTF daily interest accounting.")

SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

SECTOR_UNIVERSE = {
    "^CNXMETAL": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC", "NATIONALUM", "HINDCOPPER", "SAIL", "JSL"],
    "^CNXPSUBANK": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB", "BANKINDIA", "MAHABANK"],
    "^CNXPHARMA": ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "TORNTPHARM", "ALKEM", "MAXHEALTH", "AUROPHARMA", "BIOCON"],
    "^CNXFIN": ["BAJFINANCE", "BAJAJFINSV", "SBILIFE", "HDFCLIFE", "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN", "SBICARD", "RECLTD", "PFC"],
    "^CNXAUTO": ["M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR", "ASHOKLEY", "MOTHERSON", "BHARATFORG", "SONACOMS", "EXIDEIND"],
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
    st.header("⚙️ V11 60%-ROI Target Controls")
    capital = st.number_input("Starting Capital (₹)", value=100000, step=10000)
    mtf_leverage = st.slider("NSE MTF Margin Multiplier", 1.0, 4.0, 2.5, step=0.5)
    mtf_daily_interest_pct = st.number_input("MTF Interest (% per day on borrowed amt)", value=0.04, step=0.005, format="%.3f")
    compound_profits = st.checkbox("Reinvest / Compound Profits Into Next Trades", value=True)
    max_slots = st.slider("Max Concurrent Positions", 2, 4, 3)

    st.subheader("🎯 Entry & High-WR Exit Calibration")
    rsi2_thresh = st.slider("Single-Day RSI(2) Threshold", 6, 16, 11)
    use_cum_rsi = st.checkbox("Allow 2-Day Cumulative RSI(2) < 24", value=True)
    limit_dip_atr = st.slider("Buy Limit Dip Discount (x ATR14)", 0.25, 0.65, 0.40, step=0.05)
    gtt_target_pct = st.number_input("Resting GTT Profit Target (%)", value=2.50, step=0.25)
    be_trigger_pct = st.number_input("Fee-BE Shield Trigger (%)", value=1.25, step=0.15)
    min_snapback_pct = st.number_input("Min Gross % for SMA(5) Close Exit", value=1.25, step=0.15)
    atr_sl_mult = st.slider("Catastrophe SL (x ATR14)", 2.0, 3.5, 2.75, step=0.25)
    max_hold_days = st.slider("Max Hold Trading Days (Time Stop)", 3, 7, 5)
    delivery_fee_pct = st.number_input("Delivery STT + Charges (% per leg)", value=0.22, step=0.02)

    selected_sectors = st.multiselect(
        "Active High-Edge Sectors",
        options=list(SECTOR_UNIVERSE.keys()),
        default=["^CNXMETAL", "^CNXPSUBANK", "^CNXPHARMA", "^CNXFIN", "^CNXAUTO"],
    )
    run_btn = st.button("🚀 Run V11 3-Month 60% ROI Simulation", type="primary", use_container_width=True)


def run_v11_backtest():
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

                trend_ok = row["Close"] > row["SMA200"] and row["SMA50"] > row["SMA200"]
                oversold_ok = (row["RSI2"] <= rsi2_thresh) or (use_cum_rsi and row["CUM_RSI2"] < 24)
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
        st.warning("No swing signals triggered.")
        return

    cand_df = pd.DataFrame(candidates).sort_values(["SignalDate", "RSI2"]).reset_index(drop=True)
    open_positions = []  # list of dicts with exit_dt and realized_pnl
    trades = []
    fee_be_mult = 1.0 + (delivery_fee_pct * 2.3 / 100.0)

    for _, sig in cand_df.iterrows():
        sym = sig["Symbol"]
        df = stock_frames[sym]
        entry_idx = int(sig["EntryIdx"])
        prev_bar = df.iloc[entry_idx - 1]
        entry_row = df.iloc[entry_idx]
        entry_dt = entry_row["Date"]

        active_now = [p for p in open_positions if p["exit_dt"] >= entry_dt]
        if len(active_now) >= max_slots or any(p["symbol"] == sym for p in active_now):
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

        # Dynamic equity compounding based on trades already closed before entry_dt
        realized_so_far = sum(p["net_pnl"] for p in open_positions if p["exit_dt"] < entry_dt) if compound_profits else 0.0
        current_equity = max(capital + realized_so_far, capital * 0.5)
        slot_buying_power = (current_equity * mtf_leverage) / max_slots

        sl_price = round(entry_price - atr_sl_mult * atr, 2)
        target_price = round(entry_price * (1.0 + gtt_target_pct / 100.0), 2)
        be_trigger_price = round(entry_price * (1.0 + be_trigger_pct / 100.0), 2)
        be_locked = False

        qty = int(slot_buying_power // entry_price)
        if qty < 1:
            continue

        exit_price, exit_dt, reason = None, None, None
        hold_bars = 1
        for j in range(entry_idx, min(entry_idx + max_hold_days, len(df))):
            bar = df.iloc[j]
            hold_bars = (j - entry_idx) + 1
            bar_low = float(bar["Low"])
            bar_high = float(bar["High"])
            bar_close = float(bar["Close"])

            if bar_low <= sl_price:
                exit_price = sl_price
                exit_dt = bar["Date"]
                reason = "Fee-BE Shield Exit" if be_locked else "Catastrophe SL"
                break

            if j > entry_idx and bar_high >= target_price:
                exit_price, exit_dt, reason = target_price, bar["Date"], f"GTT +{gtt_target_pct:.2f}% Target"
                break

            if not be_locked and bar_high >= be_trigger_price:
                sl_price = round(entry_price * fee_be_mult, 2)
                be_locked = True

            gross_ret_pct = ((bar_close - entry_price) / entry_price) * 100.0
            if j > entry_idx and bar_close > float(bar["SMA5"]) and gross_ret_pct >= min_snapback_pct:
                exit_price, exit_dt, reason = bar_close, bar["Date"], "Fee-Cleared SMA(5) Exit"
                break

        if exit_price is None:
            last_bar = df.iloc[min(entry_idx + max_hold_days - 1, len(df) - 1)]
            exit_price, exit_dt, reason = float(last_bar["Close"]), last_bar["Date"], f"Day-{max_hold_days} Time Exit"

        deployed_val = entry_price * qty
        own_cash_used = deployed_val / mtf_leverage
        borrowed_amt = max(deployed_val - own_cash_used, 0.0)
        cal_days = max((exit_dt - entry_dt).days, 1)

        gross = (exit_price - entry_price) * qty
        stt_fees = (entry_price + exit_price) * qty * (delivery_fee_pct / 100.0)
        mtf_interest = borrowed_amt * (mtf_daily_interest_pct / 100.0) * cal_days
        net = round(gross - stt_fees - mtf_interest, 2)

        open_positions.append({"symbol": sym, "exit_dt": exit_dt, "net_pnl": net})
        trades.append({
            "Entry Date": entry_dt,
            "Exit Date": exit_dt,
            "Symbol": sym,
            "Sector": sig["Sector"],
            "Qty": qty,
            "Exposure (₹)": round(deployed_val, 2),
            "Entry": round(entry_price, 2),
            "Exit": round(exit_price, 2),
            "Reason": reason,
            "MTF Int (₹)": round(mtf_interest, 2),
            "Net P&L (₹)": net,
            "Price Move %": round(((exit_price - entry_price) / entry_price) * 100, 2),
        })

    res = pd.DataFrame(trades).sort_values("Exit Date").reset_index(drop=True)
    res["Equity Curve (₹)"] = capital + res["Net P&L (₹)"].cumsum()

    wins = res[res["Net P&L (₹)"] > 0]
    losses = res[res["Net P&L (₹)"] <= 0]
    wr = (len(wins) / len(res)) * 100
    pf = wins["Net P&L (₹)"].sum() / abs(losses["Net P&L (₹)"].sum()) if len(losses) > 0 else np.inf
    total_net = res["Net P&L (₹)"].sum()
    total_roi = (total_net / capital) * 100

    # Calculate 3-Month (90-Day) Equivalent Pace
    span_days = max((pd.to_datetime(res["Exit Date"]).max() - pd.to_datetime(res["Entry Date"]).min()).days, 1)
    est_3m_pnl = total_net * (90.0 / span_days)
    est_3m_roi = (est_3m_pnl / capital) * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Net P&L", f"₹{total_net:,.2f}", delta=f"{total_roi:.1f}% Total ROI")
    c2.metric("3-Month Pace (90d)", f"₹{est_3m_pnl:,.2f}", delta=f"{est_3m_roi:.1f}% / 3 Mos (Target: 60%)")
    c3.metric("Win Rate", f"{wr:.1f}%")
    c4.metric("Total Trades", len(res))
    c5.metric("Profit Factor", f"{pf:.2f}")

    st.line_chart(res.set_index("Exit Date")["Equity Curve (₹)"])
    st.dataframe(res, use_container_width=True)


if run_btn:
    run_v11_backtest()
