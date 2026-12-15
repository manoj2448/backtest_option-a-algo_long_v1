import json
import ssl
import time as pytime
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import time
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="V9 NIFTY-500 Backtester (10:00–11:15 Window + Circuit Breaker)", layout="wide")
st.title("🚀 V9 Asymmetric Strategy Backtester — 10:00–11:15 Window + Daily Circuit Breaker")
st.caption("V9-BUY (Pure Hold) + V9-SHORT (1:2 Sniper) • 10:00–11:15 AM IST Power Window • -₹1,200 Daily Loss Circuit Breaker")

SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

# 150 Liquid NIFTY-500 Stocks mapped to 10 Official NSE Sector Indices
# + 27 Curated High-Volume Unmapped Stocks routed to NIFTY 500 (^CRSLDX)
NIFTY500_SECTOR_UNIVERSE = {
    "^NSEBANK": [
        "HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
        "FEDERALBNK", "AUBANK", "BANDHANBNK", "IDFCFIRSTB", "RBLBANK", "KARURVYSYA", "CUB"
    ],
    "^CNXPSUBANK": [
        "SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "BANKINDIA", "INDIANB", "MAHABANK"
    ],
    "^CNXFIN": [
        "BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN", "CHOLAFIN", "JIOFIN",
        "PFC", "RECLTD", "MUTHOOTFIN", "MANAPPURAM", "LICHSGFIN", "SBICARD",
        "HDFCLIFE", "SBILIFE", "ICICIPRULI", "LTF", "IIFL", "ANGELONE", "CGCL",
        "APTUS", "PAYTM", "POLICYBZR", "TFCILTD"
    ],
    "^CNXAUTO": [
        "M&M", "MARUTI", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR",
        "ASHOKLEY", "BHARATFORG", "MOTHERSON", "BALKRISIND", "MRF", "APOLLOTYRE",
        "EXIDEIND", "SONACOMS", "TMPV", "BELRISE"
    ],
    "^CNXPHARMA": [
        "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA",
        "TORNTPHARM", "ALKEM", "BIOCON", "ZYDUSLIFE", "GLENMARK", "LAURUSLABS",
        "IPCALAB", "MAXHEALTH", "PPLPHARMA", "APOLLO"
    ],
    "^CNXMETAL": [
        "TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "JINDALSTEL", "NMDC",
        "NATIONALUM", "SAIL", "HINDZINC", "HINDCOPPER", "APLAPOLLO", "JSL", "WELCORP"
    ],
    "^CNXENERGY": [
        "RELIANCE", "NTPC", "POWERGRID", "ONGC", "BPCL", "TATAPOWER",
        "GAIL", "IOC", "HINDPETRO", "COALINDIA", "PETRONET", "OIL", "NHPC",
        "ADANIGREEN", "ADANIPOWER", "MRPL"
    ],
    "^CNXFMCG": [
        "ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "VBL",
        "GODREJCP", "DABUR", "MARICO", "COLPAL", "UBL", "UNITDSPR", "RADICO",
        "TRENT", "TITAN", "NYKAA", "SWIGGY", "ETERNAL", "FIRSTCRY", "KALYANKJIL",
        "CROMPTON", "WELSPUNLIV", "DHAMPURSUG"
    ],
    "^CNXINFRA": [
        "LT", "BEL", "BHEL", "RVNL", "IRFC", "HAL", "ADANIPORTS",
        "SIEMENS", "ABB", "CGPOWER", "CUMMINSIND", "KEC", "SUZLON", "DLF",
        "GODREJPROP", "INDHOTEL", "ITCHOTELS", "BHARTIARTL", "HFCL", "ENGINERSIN",
        "JWL", "AFCONS", "TDPOWERSYS", "GREAVESCOT", "PRAJIND", "TATACHEM"
    ],
    "^CNXIT": [
        "TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT",
        "COFORGE", "MPHASIS", "KPITTECH", "HAPPSTMNDS", "QUICKHEAL", "SAKSOFT", "PINELABS"
    ],
    "UNMAPPED_HIGH_VOL": [
        "SHADOWFAX", "URBANCO", "IVALUE", "MEESHO", "CUPID", "ZETWERK",
        "VAML", "TMCV", "JPL", "GROWW", "PFOCUS", "RATNAVEER", "SGMART",
        "LICI", "LENSKART", "BLSPOLY", "MARSONS", "ARIS", "TIMETECHNO",
        "VIKRAMSOLR", "HEGAM", "VEEGALAND", "LALITHAA", "ITI", "EPACKPEB",
        "HUBTOWN", "KITEX"
    ],
}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_intraday_history(ticker: str, interval: str = "15m", range_str: str = "60d") -> pd.DataFrame:
    encoded = ticker.replace("^", "%5E")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?interval={interval}&range={range_str}"
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "Time": pd.to_datetime(res["timestamp"], unit="s", utc=True),
                "Open": q["open"],
                "High": q["high"],
                "Low": q["low"],
                "Close": q["close"],
                "Volume": q["volume"],
            }).dropna()
            if df.empty:
                return df
            df["IST"] = df["Time"].dt.tz_convert("Asia/Kolkata")
            df["Date"] = df["IST"].dt.date
            df["Clock"] = df["IST"].dt.time
            return df
        except Exception:
            pytime.sleep(0.25 * (attempt + 1))
    return pd.DataFrame()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = tp * df["Volume"]
    df["VWAP"] = df.groupby("Date")["PV"].cumsum() / df.groupby("Date")["Volume"].cumsum().replace(0, np.nan)

    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["VolMA20"] = df["Volume"].rolling(20).mean()

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["ATR_Pct"] = (df["ATR"] / df["Close"]) * 100.0

    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_smooth
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    df["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + gain / loss))
    return df


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ Capital, Risk & Circuit Breaker")
    capital = st.number_input("Total Capital (₹)", value=60000, step=10000)
    leverage = st.slider("Intraday Leverage (x)", 1, 5, 5)
    max_concurrent = st.slider("Max Concurrent Open Trades (0 = Unlimited)", 0, 8, 4)
    risk_per_trade = st.slider("Risk Unit Per Trade (₹)", 200, 1000, 600, step=50)
    daily_loss_limit = st.number_input(
        "Daily Loss Circuit Breaker (₹)",
        min_value=300,
        max_value=10000,
        value=1200,
        step=100,
        help="Halts new entries for the rest of the day once realized net loss hits -₹1,200.",
    )
    fee_per_cycle = st.number_input("Groww Round-Trip Fee (₹)", value=60, step=5)

    st.subheader("🌐 Universe & Session Window")
    default_sectors = [s for s in NIFTY500_SECTOR_UNIVERSE.keys() if s != "^CNXIT"]
    selected_sectors = st.multiselect(
        "Active NSE Sectors + Unmapped High-Vol Bucket",
        options=list(NIFTY500_SECTOR_UNIVERSE.keys()),
        default=default_sectors,
    )
    unmapped_vol_mult = st.slider(
        "Unmapped Stocks Min Volume Surge (x)",
        min_value=1.0,
        max_value=3.0,
        value=2.00,
        step=0.10,
    )
    unmapped_min_avg_vol = st.number_input(
        "Unmapped Min 20-Bar Avg Volume",
        min_value=5000,
        max_value=200000,
        value=25000,
        step=5000,
    )
    session_mode = st.selectbox(
        "Entry Time Window (IST)",
        [
            "Prime Window (10:00 – 11:15) (Recommended)",
            "Extended Morning (10:00 – 11:30)",
            "Full Morning (09:45 – 11:30)",
            "Prime (10:00 – 11:15) + Post-Lunch (13:30 – 14:15)",
        ],
    )
    min_sector_move = st.slider("Min Sector / ^CRSLDX Move (%)", 0.15, 0.60, 0.25, step=0.05)

    st.subheader("🟢 V9-BUY Side Rules")
    buy_adx_min = st.slider("BUY Minimum ADX(14)", 24, 40, 32)
    buy_vol_mult = st.slider("BUY Minimum Volume Surge (x)", 0.6, 2.0, 0.90, step=0.05)
    buy_exit_mode = st.selectbox(
        "BUY Exit Engine",
        [
            "Pure Hold to 3:15 PM (V9 Top Profit Baseline)",
            "Smart Hold: Lock +₹120 Net at +1.4R, Hold Rest to 3:15 PM",
            "Fixed 1:2.0 Net Target (BE Lock at +1.3R)",
        ],
    )

    st.subheader("🔴 V9-SHORT Side Rules")
    short_adx_min = st.slider("SHORT Minimum ADX(14)", 26, 42, 34)
    short_vol_mult = st.slider("SHORT Minimum Volume Surge (x)", 0.8, 2.5, 1.40, step=0.05)
    short_exit_mode = st.selectbox(
        "SHORT Exit Engine",
        [
            "Fixed 1:2.0 Net Target (BE Lock at +1.3R) (V6/V9 Winner)",
            "Smart Hold: Lock +₹120 Net at +1.4R, Hold Rest to 3:15 PM",
            "Pure Hold to 3:15 PM",
        ],
    )

    run_btn = st.button("🚀 Run V9 Backtest (10:00–11:15 + -₹1,200 Breaker)", type="primary", use_container_width=True)


def is_in_entry_window(clk: time, mode: str) -> bool:
    if mode.startswith("Prime Window"):
        return time(10, 0) <= clk <= time(11, 15)
    if mode.startswith("Extended Morning"):
        return time(10, 0) <= clk <= time(11, 30)
    if mode.startswith("Full Morning"):
        return time(9, 45) <= clk <= time(11, 30)
    if mode.startswith("Prime (10:00"):
        return (time(10, 0) <= clk <= time(11, 15)) or (time(13, 30) <= clk <= time(14, 15))
    return time(10, 0) <= clk <= time(11, 15)


def run_v9_backtest():
    if not selected_sectors:
        st.error("Select at least one sector in the sidebar.")
        return

    # 1. Fetch Official Sector Indices + NIFTY 500 (^CRSLDX) & NIFTY 50 (^NSEI)
    indices_to_fetch = [s for s in NIFTY500_SECTOR_UNIVERSE.keys() if s.startswith("^")] + ["^CRSLDX", "^NSEI"]
    sector_data = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        sec_futures = {ex.submit(fetch_intraday_history, idx_t, "15m", "60d"): idx_t for idx_t in set(indices_to_fetch)}
        for fut, sec_idx in sec_futures.items():
            sdf = fut.result()
            if not sdf.empty:
                daily_prev = sdf.groupby("Date")["Close"].last().shift(1)
                sdf["PrevDayClose"] = sdf["Date"].map(daily_prev)
                sdf["SecPct"] = ((sdf["Close"] - sdf["PrevDayClose"]) / sdf["PrevDayClose"]) * 100.0
                sector_data[sec_idx] = sdf.set_index("IST")["SecPct"].to_dict()

    broad_market_map = sector_data.get("^CRSLDX") or sector_data.get("^NSEI") or {}

    # 2. Fetch all selected stocks in parallel
    all_symbols = list(dict.fromkeys(sym for sec in selected_sectors for sym in NIFTY500_SECTOR_UNIVERSE[sec]))
    stock_frames = {}
    progress = st.progress(0, text=f"Downloading 60-day 15m data for {len(all_symbols)} stocks...")

    def load_symbol(sym):
        pytime.sleep(0.025)
        df = fetch_intraday_history(f"{sym}.NS", interval="15m", range_str="60d")
        if df.empty or len(df) < 50:
            return sym, None
        df = compute_indicators(df)
        return sym, {d: g.reset_index(drop=True) for d, g in df.groupby("Date")}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for idx, (sym, frames) in enumerate(ex.map(load_symbol, all_symbols)):
            if (idx + 1) % 10 == 0 or (idx + 1) == len(all_symbols):
                progress.progress(
                    (idx + 1) / len(all_symbols),
                    text=f"Loaded {len(stock_frames)}/{idx + 1} stocks...",
                )
            if frames:
                stock_frames[sym] = frames
    progress.empty()

    # 3. Scan for Asymmetric Setups inside the Selected Entry Window
    cands_by_day = {}
    for sec_idx in selected_sectors:
        is_unmapped_group = (sec_idx == "UNMAPPED_HIGH_VOL")
        sec_map = broad_market_map if is_unmapped_group else sector_data.get(sec_idx, {})

        for sym in NIFTY500_SECTOR_UNIVERSE[sec_idx]:
            if sym not in stock_frames:
                continue
            for day, day_df in stock_frames[sym].items():
                if len(day_df) < 8:
                    continue
                day_open = float(day_df.iloc[0]["Open"])
                for i in range(2, len(day_df)):
                    row = day_df.iloc[i]
                    prev = day_df.iloc[i - 1]
                    clk = row["Clock"]
                    if not is_in_entry_window(clk, session_mode):
                        continue
                    if np.isnan(row["ADX"]) or np.isnan(row["ATR"]) or np.isnan(row["VolMA20"]):
                        continue
                    if row["ATR_Pct"] < 0.30:
                        continue
                    if is_unmapped_group and row["VolMA20"] < unmapped_min_avg_vol:
                        continue

                    close_p, open_p = float(row["Close"]), float(row["Open"])
                    low_p, high_p = float(row["Low"]), float(row["High"])
                    vwap_p, ema9_p, ema21_p = float(row["VWAP"]), float(row["EMA9"]), float(row["EMA21"])
                    sec_pct = sec_map.get(row["IST"], 0.0)
                    day_move_pct = ((close_p - day_open) / day_open) * 100.0
                    vol_ratio = float(row["Volume"] / row["VolMA20"]) if row["VolMA20"] > 0 else 0.0

                    req_buy_vol = max(buy_vol_mult, unmapped_vol_mult) if is_unmapped_group else buy_vol_mult
                    req_short_vol = max(short_vol_mult, unmapped_vol_mult) if is_unmapped_group else short_vol_mult

                    side = None
                    # V9-BUY Engine
                    pulled_long = (
                        (prev["Low"] <= prev["EMA9"] * 1.004)
                        or (low_p <= ema9_p * 1.004)
                        or (low_p <= vwap_p * 1.0025)
                    )
                    if (
                        0.35 <= day_move_pct <= 4.00
                        and close_p > vwap_p
                        and ema9_p > ema21_p
                        and pulled_long
                        and close_p > open_p
                        and close_p > ema9_p
                        and close_p > float(prev["High"])
                        and 52 <= row["RSI"] <= 68
                        and row["ADX"] >= buy_adx_min
                        and vol_ratio >= req_buy_vol
                        and sec_pct >= min_sector_move
                    ):
                        side = "BUY"

                    # V9-SHORT Engine
                    pulled_short = (
                        (prev["High"] >= prev["EMA9"] * 0.996)
                        or (high_p >= ema9_p * 0.996)
                        or (high_p >= vwap_p * 0.9975)
                    )
                    if (
                        side is None
                        and -4.00 <= day_move_pct <= -0.35
                        and close_p < vwap_p
                        and ema9_p < ema21_p
                        and pulled_short
                        and close_p < open_p
                        and close_p < ema9_p
                        and close_p < float(prev["Low"])
                        and 32 <= row["RSI"] <= 48
                        and row["ADX"] >= short_adx_min
                        and vol_ratio >= req_short_vol
                        and sec_pct <= -min_sector_move
                    ):
                        side = "SHORT"

                    if side:
                        struct_dist = abs(close_p - ema21_p) + (0.4 * float(row["ATR"]))
                        risk_dist = max(struct_dist, close_p * 0.0055)
                        cands_by_day.setdefault(day, []).append({
                            "entry_clock": clk,
                            "symbol": sym,
                            "sector": sec_idx,
                            "side": side,
                            "entry": round(close_p, 2),
                            "risk_dist": risk_dist,
                            "vol_ratio": vol_ratio,
                        })
                        break  # Max 1 signal per symbol per day

    # 4. Chronological Execution with Slot Pooling & -₹1,200 Daily Circuit Breaker
    trades = []
    breaker_trigger_days = set()
    blocked_by_breaker = 0
    margin_per_slot = (capital / max_concurrent) if max_concurrent > 0 else capital

    for day, day_cands in sorted(cands_by_day.items()):
        day_cands = sorted(day_cands, key=lambda x: (x["entry_clock"], -x["vol_ratio"]))
        active_positions = []
        used_symbols = set()
        day_realized_net = 0.0
        breaker_tripped = False

        all_clocks = sorted(
            {c["entry_clock"] for c in day_cands}
            | {time(h, m) for h in range(9, 16) for m in (0, 15, 30, 45) if time(9, 45) <= time(h, m) <= time(15, 15)}
        )

        for clk in all_clocks:
            still_open = []
            for pos in active_positions:
                sdf = stock_frames[pos["symbol"]][day]
                bar = sdf[sdf["Clock"] == clk]
                side_exit_mode = buy_exit_mode if pos["side"] == "BUY" else short_exit_mode

                if bar.empty:
                    if clk >= time(15, 15):
                        last_close = float(sdf.iloc[-1]["Close"])
                        gross = (last_close - pos["entry"]) * pos["qty"] if pos["side"] == "BUY" else (pos["entry"] - last_close) * pos["qty"]
                        net = round(gross - fee_per_cycle, 2)
                        day_realized_net += net
                        trades.append({
                            "Date": day, "Entry Time": pos["entry_time"], "Exit Time": "15:15",
                            "Symbol": pos["symbol"], "Sector": pos["sector"], "Side": pos["side"],
                            "Engine": "V9-BUY" if pos["side"] == "BUY" else "V9-SHORT",
                            "Qty": pos["qty"], "Margin Used (₹)": pos["margin"], "Entry": pos["entry"],
                            "Exit": round(last_close, 2), "Reason": "3:15 PM Square-Off",
                            "Gross P&L": round(gross, 2), "Net P&L": net,
                        })
                    else:
                        still_open.append(pos)
                    continue

                row = bar.iloc[0]
                high_p, low_p, close_p = float(row["High"]), float(row["Low"]), float(row["Close"])

                if not pos["locked"] and "Pure Hold" not in side_exit_mode:
                    trigger_r = 1.3 if "Fixed" in side_exit_mode else 1.4
                    unrealized = (high_p - pos["entry"]) * pos["qty"] if pos["side"] == "BUY" else (pos["entry"] - low_p) * pos["qty"]
                    if unrealized >= trigger_r * risk_per_trade:
                        lock_gross = (fee_per_cycle + 20.0) if "Fixed" in side_exit_mode else (fee_per_cycle + 120.0)
                        offset = lock_gross / pos["qty"]
                        pos["sl"] = round(pos["entry"] + offset, 2) if pos["side"] == "BUY" else round(pos["entry"] - offset, 2)
                        pos["locked"] = True

                exit_price, reason = None, None
                if pos["side"] == "BUY":
                    if low_p <= pos["sl"]:
                        exit_price, reason = pos["sl"], ("Profit-Lock Stop" if pos["locked"] else "Stop-Loss")
                    elif pos["target"] and high_p >= pos["target"]:
                        exit_price, reason = pos["target"], "Target 1:2 Hit"
                else:
                    if high_p >= pos["sl"]:
                        exit_price, reason = pos["sl"], ("Profit-Lock Stop" if pos["locked"] else "Stop-Loss")
                    elif pos["target"] and low_p <= pos["target"]:
                        exit_price, reason = pos["target"], "Target 1:2 Hit"

                if exit_price is None and clk >= time(15, 15):
                    exit_price, reason = close_p, "3:15 PM Square-Off"

                if exit_price is not None:
                    gross = (exit_price - pos["entry"]) * pos["qty"] if pos["side"] == "BUY" else (pos["entry"] - exit_price) * pos["qty"]
                    net = round(gross - fee_per_cycle, 2)
                    day_realized_net += net
                    trades.append({
                        "Date": day, "Entry Time": pos["entry_time"], "Exit Time": clk.strftime("%H:%M"),
                        "Symbol": pos["symbol"], "Sector": pos["sector"], "Side": pos["side"],
                        "Engine": "V9-BUY" if pos["side"] == "BUY" else "V9-SHORT",
                        "Qty": pos["qty"], "Margin Used (₹)": pos["margin"], "Entry": pos["entry"],
                        "Exit": round(exit_price, 2), "Reason": reason,
                        "Gross P&L": round(gross, 2), "Net P&L": net,
                    })
                else:
                    still_open.append(pos)
            active_positions = still_open

            # Check Daily Circuit Breaker (-₹1,200 realized net loss)
            if day_realized_net <= -float(daily_loss_limit):
                breaker_tripped = True
                breaker_trigger_days.add(day)

            # Evaluate new candidates at this clock
            for cand in [c for c in day_cands if c["entry_clock"] == clk]:
                if breaker_tripped:
                    blocked_by_breaker += 1
                    continue
                if cand["symbol"] in used_symbols:
                    continue
                if max_concurrent > 0 and len(active_positions) >= max_concurrent:
                    break
                max_qty = int((margin_per_slot * leverage) // cand["entry"])
                qty = min(int(risk_per_trade // cand["risk_dist"]), max_qty)
                if qty >= 1:
                    side_exit_mode = buy_exit_mode if cand["side"] == "BUY" else short_exit_mode
                    sl = round(cand["entry"] - cand["risk_dist"], 2) if cand["side"] == "BUY" else round(cand["entry"] + cand["risk_dist"], 2)
                    target = None
                    if "Fixed" in side_exit_mode:
                        fee_buf = fee_per_cycle / qty
                        target = (
                            round(cand["entry"] + (2.0 * cand["risk_dist"]) + fee_buf, 2)
                            if cand["side"] == "BUY"
                            else round(cand["entry"] - (2.0 * cand["risk_dist"]) - fee_buf, 2)
                        )
                    active_positions.append({
                        "symbol": cand["symbol"], "sector": cand["sector"], "side": cand["side"],
                        "entry": cand["entry"], "sl": sl, "target": target, "qty": qty,
                        "margin": round((qty * cand["entry"]) / leverage, 2),
                        "entry_time": clk.strftime("%H:%M"), "locked": False,
                    })
                    used_symbols.add(cand["symbol"])

    if not trades:
        st.warning("No trades triggered with current parameters.")
        return

    res_df = pd.DataFrame(trades).sort_values(["Date", "Entry Time", "Symbol"]).reset_index(drop=True)
    total_trades = len(res_df)
    wins = res_df[res_df["Net P&L"] > 0]
    losses = res_df[res_df["Net P&L"] <= 0]
    win_rate = (len(wins) / total_trades) * 100.0
    net_pnl = res_df["Net P&L"].sum()
    gross_pnl = res_df["Gross P&L"].sum()
    total_fees = total_trades * fee_per_cycle
    pf = wins["Net P&L"].sum() / abs(losses["Net P&L"].sum()) if len(losses) > 0 and losses["Net P&L"].sum() != 0 else np.inf

    st.success(
        f"Scanned {len(stock_frames)} stocks ({session_mode}) • "
        f"Circuit Breaker (-₹{daily_loss_limit}) triggered on {len(breaker_trigger_days)} day(s), blocking {blocked_by_breaker} follow-on entries."
    )
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Net P&L (After ₹60 Fees)", f"₹{net_pnl:,.2f}", delta=f"Gross: ₹{gross_pnl:,.2f}")
    c2.metric("Total Trades", total_trades, delta=f"Fees: -₹{total_fees:,}")
    c3.metric("Win Rate (Net > ₹0)", f"{win_rate:.1f}%")
    c4.metric("Profit Factor", f"{pf:.2f}")
    c5.metric("Avg Net Trade", f"₹{res_df['Net P&L'].mean():,.2f}")
    c6.metric("Breaker Halts", f"{len(breaker_trigger_days)} Days", delta=f"{blocked_by_breaker} trades blocked")

    res_df["Equity Curve (₹)"] = capital + res_df["Net P&L"].cumsum()
    st.subheader("Chronological Equity Curve (Net After ₹60 Round-Trip Fees)")
    st.line_chart(res_df["Equity Curve (₹)"])

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.subheader("V9-BUY vs. V9-SHORT")
        st.dataframe(
            res_df.groupby("Engine").agg(
                Trades=("Net P&L", "count"),
                Win_Rate=("Net P&L", lambda s: round((s > 0).mean() * 100, 1)),
                Gross_PnL=("Gross P&L", "sum"),
                Net_PnL=("Net P&L", "sum"),
            ).reset_index(),
            use_container_width=True,
        )
    with col_b:
        st.subheader("Breakdown by Exit Reason")
        st.dataframe(
            res_df.groupby("Reason").agg(
                Trades=("Net P&L", "count"),
                Net_PnL=("Net P&L", "sum"),
                Avg_Net=("Net P&L", "mean"),
            ).reset_index(),
            use_container_width=True,
        )
    with col_c:
        st.subheader("Breakdown by Sector")
        st.dataframe(
            res_df.groupby("Sector").agg(
                Trades=("Net P&L", "count"),
                Win_Rate=("Net P&L", lambda s: round((s > 0).mean() * 100, 1)),
                Net_PnL=("Net P&L", "sum"),
            ).reset_index(),
            use_container_width=True,
        )

    st.subheader("Daily P&L Summary (Circuit Breaker Audit)")
    daily_summary = res_df.groupby("Date").agg(
        Trades=("Net P&L", "count"),
        Wins=("Net P&L", lambda s: int((s > 0).sum())),
        Losses=("Net P&L", lambda s: int((s <= 0).sum())),
        Gross_PnL=("Gross P&L", "sum"),
        Net_PnL=("Net P&L", "sum"),
    ).reset_index()
    daily_summary["Breaker_Tripped"] = daily_summary["Date"].isin(breaker_trigger_days)
    st.dataframe(daily_summary, use_container_width=True)

    st.subheader("Full Chronological Trade Ledger")
    st.dataframe(res_df, use_container_width=True)


if run_btn:
    run_v9_backtest()