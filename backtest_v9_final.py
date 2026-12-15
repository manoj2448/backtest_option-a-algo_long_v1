import json
import ssl
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="V10-Swing 80%+ Win-Rate Backtester", layout="wide")
st.title("📈 V10-Swing: Institutional RSI(2) Mean-Reversion Long Engine")
st.caption("Designed for 80%+ Win Rate on NSE NIFTY-500 Sector Leaders using Daily Trend + Panic-Dip Snapbacks.")

SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

SECTOR_UNIVERSE = {
    "^CNXAUTO": ["M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR", "ASHOKLEY", "MOTHERSON", "BHARATFORG"],
    "^CNXFIN": ["BAJFINANCE", "BAJAJFINSV", "SBILIFE", "HDFCLIFE", "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN", "SBICARD"],
    "^CNXMETAL": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC", "NATIONALUM", "HINDCOPPER"],
    "^CNXINFRA": ["LT", "BHARTIARTL", "NTPC", "POWERGRID", "ADANIPORTS", "BEL", "HAL", "SIEMENS"],
    "^CNXPHARMA": ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "TORNTPHARM", "ALKEM", "MAXHEALTH"],
    "^CNXFMCG": ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "VBL", "GODREJCP", "MARICO"],
    "^CNXPSUBANK": ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB"],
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

    # Wilder's RSI(2)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean().replace(0, np.nan)
    df["RSI2"] = (100 - (100 / (1 + gain / loss))).fillna(50)

    # ATR(14)
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()
    return df


with st.sidebar:
    st.header("⚙️ V10-Swing Parameters")
    capital = st.number_input("Total Swing Capital (₹)", value=100000, step=10000)
    max_slots = st.slider("Max Concurrent Positions", 2, 8, 5)
    rsi2_thresh = st.slider("RSI(2) Oversold Entry Threshold", 5, 20, 10)
    atr_sl_mult = st.slider("Catastrophe SL (x ATR14)", 1.5, 4.0, 2.5, step=0.25)
    max_hold_days = st.slider("Max Hold Days (Time Stop)", 4, 12, 7)
    delivery_fee_pct = st.number_input("Delivery STT + Charges (%)", value=0.22, step=0.02)
    run_btn = st.button("🚀 Run 2-Year Swing Backtest", type="primary", use_container_width=True)


def run_swing_backtest():
    nifty = fetch_daily_history("^NSEI", "2y")
    if nifty.empty:
        st.error("Failed to fetch NIFTY 50 data.")
        return
    nifty["NIFTY_SMA200"] = nifty["Close"].rolling(200).mean()
    nifty_bull_map = dict(zip(nifty["Date"], nifty["Close"] > nifty["NIFTY_SMA200"]))

    sector_bull_maps = {}
    for sec in SECTOR_UNIVERSE:
        sdf = fetch_daily_history(sec, "2y")
        if not sdf.empty:
            sdf["SEC_SMA50"] = sdf["Close"].rolling(50).mean()
            sector_bull_maps[sec] = dict(zip(sdf["Date"], sdf["Close"] > sdf["SEC_SMA50"]))

    candidates = []
    stock_frames = {}
    for sec, syms in SECTOR_UNIVERSE.items():
        sec_map = sector_bull_maps.get(sec, {})
        for sym in syms:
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
                if (
                    row["Close"] > row["SMA200"]
                    and row["SMA50"] > row["SMA200"]
                    and row["RSI2"] < rsi2_thresh
                    and row["Close"] <= row["EMA20"] * 1.015
                ):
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
    slot_alloc = capital / max_slots
    open_until = {}  # sym -> exit_date
    trades = []

    for _, sig in cand_df.iterrows():
        sym = sig["Symbol"]
        df = stock_frames[sym]
        entry_idx = int(sig["EntryIdx"])
        entry_row = df.iloc[entry_idx]
        entry_dt = entry_row["Date"]

        # Enforce concurrent slot limit & 1 active trade per symbol
        active_count = sum(1 for end_dt in open_until.values() if end_dt >= entry_dt)
        if active_count >= max_slots or open_until.get(sym, pd.Timestamp.min.date()) >= entry_dt:
            continue

        entry_price = float(entry_row["Open"])
        atr = float(df.iloc[entry_idx - 1]["ATR14"])
        if np.isnan(atr) or atr <= 0:
            continue

        sl_price = round(entry_price - atr_sl_mult * atr, 2)
        qty = int(slot_alloc // entry_price)
        if qty < 1:
            continue

        exit_price, exit_dt, reason = None, None, None
        for j in range(entry_idx, min(entry_idx + max_hold_days, len(df))):
            bar = df.iloc[j]
            if float(bar["Low"]) <= sl_price:
                exit_price, exit_dt, reason = sl_price, bar["Date"], "Catastrophe SL"
                break
            if j > entry_idx and float(bar["Close"]) > float(bar["SMA5"]):
                exit_price, exit_dt, reason = float(bar["Close"]), bar["Date"], "SMA(5) Snapback Exit"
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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net P&L (After STT/Fees)", f"₹{res['Net P&L (₹)'].sum():,.2f}")
    c2.metric("Win Rate", f"{wr:.1f}%")
    c3.metric("Total Swing Trades", len(res))
    c4.metric("Profit Factor", f"{pf:.2f}")

    res["Equity Curve (₹)"] = capital + res["Net P&L (₹)"].cumsum()
    st.line_chart(res.set_index("Exit Date")["Equity Curve (₹)"])
    st.dataframe(res, use_container_width=True)


if run_btn:
    run_swing_backtest()
