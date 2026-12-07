"""
NSE Breakout Scanner + Backtest (StocksPilot-style) with optional option-chain confirmation.

    pip install -r requirements.txt
    streamlit run breakout_finder.py

Educational tool, not investment advice.
"""
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

FALLBACK = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "AXISBANK", "ITC", "LT",
            "BHARTIARTL", "KOTAKBANK", "TATAMOTORS", "MARUTI", "SUNPHARMA", "BAJFINANCE", "HCLTECH",
            "WIPRO", "ADANIENT", "TATASTEEL", "JSWSTEEL", "ONGC", "NTPC", "POWERGRID", "COALINDIA",
            "M&M", "TITAN", "ULTRACEMCO", "HINDALCO", "DLF", "TRENT", "BEL", "HAL", "BPCL", "IOC",
            "VEDL", "PNB", "BANKBARODA", "CANBK", "TVSMOTOR", "EICHERMOT", "CIPLA", "DRREDDY",
            "APOLLOHOSP", "INDIGO", "IRCTC", "PFC", "RECLTD", "SIEMENS", "ABB", "POLYCAB"]
INDEX = {"NIFTY F&O": "SECURITIES IN F&O", "NIFTY 50": "NIFTY 50", "NIFTY 200": "NIFTY 200"}
FEATS = ["vol_x", "ext", "base", "pos"]
K = 40  # nearest past signals used for "Similar patterns"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
           "Referer": "https://www.nseindia.com/option-chain"}


# ------------------------------------------------------------------ NSE data
def nse_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get("https://www.nseindia.com", timeout=10)
    return s


@st.cache_data(ttl=3600)
def universe(name):
    try:
        r = nse_session().get("https://www.nseindia.com/api/equity-stockIndices?index="
                              + quote(INDEX[name]), timeout=10)
        syms = [d["symbol"] for d in r.json()["data"]
                if d.get("symbol") and not d["symbol"].startswith("NIFTY")]
        return syms or FALLBACK
    except Exception:
        return FALLBACK  # NSE often blocks cloud servers


def fetch_chain(s, symbol):
    """Nearest-expiry option chain -> (spot, DataFrame). NSE changes this API often."""
    sym, rows, spot = quote(symbol), None, None
    try:
        exp = s.get(f"https://www.nseindia.com/api/option-chain-contract-info?symbol={sym}",
                    timeout=10).json()["expiryDates"][0]
        d = s.get(f"https://www.nseindia.com/api/option-chain-v3?type=Equity&symbol={sym}"
                  f"&expiry={quote(exp)}", timeout=10).json()["records"]
        rows, spot = d["data"], d["underlyingValue"]
    except Exception:
        pass
    if rows is None:
        d = s.get(f"https://www.nseindia.com/api/option-chain-equities?symbol={sym}",
                  timeout=10).json()["records"]
        spot, rows = d["underlyingValue"], [r for r in d["data"] if r["expiryDate"] == d["expiryDates"][0]]
    out = [{"strike": r["strikePrice"],
            "ce_oi": r.get("CE", {}).get("openInterest", 0), "ce_chg": r.get("CE", {}).get("changeinOpenInterest", 0),
            "pe_oi": r.get("PE", {}).get("openInterest", 0), "pe_chg": r.get("PE", {}).get("changeinOpenInterest", 0)}
           for r in rows]
    return spot, pd.DataFrame(out)


def chain_signal(spot, df):
    """Bullish confirmation score 0-3 from the option chain."""
    pcr = df.pe_oi.sum() / max(df.ce_oi.sum(), 1)
    res = df.loc[df.ce_oi.idxmax(), "strike"]
    sup = df.loc[df.pe_oi.idxmax(), "strike"]
    near = df[(df.strike > spot * 0.95) & (df.strike < spot * 1.05)]
    ce, pe = near.ce_chg.sum(), near.pe_chg.sum()
    return {"PCR": round(pcr, 2), "Res (max CE OI)": res, "Sup (max PE OI)": sup,
            "CE OI chg": int(ce), "PE OI chg": int(pe),
            "Chain score /3": int((pcr >= 1) + (pe > ce) + (spot > res or ce < 0))}


# ---------------------------------------------------------- scan + backtest
@st.cache_data(ttl=1800, show_spinner=False)
def download(symbols):
    return yf.download([s + ".NS" for s in symbols], period="5y", interval="1d",
                       group_by="ticker", auto_adjust=True, progress=False, threads=True)


def prep(d, p):
    """Add indicators and the breakout signal column to an OHLCV frame."""
    d = d.copy()
    pc = d.Close.shift(1)
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    lvl = d.High.rolling(p["lb"]).max().shift(1)
    d["atr"], d["level"] = atr, lvl
    d["vol_x"] = d.Volume / d.Volume.rolling(20).mean().shift(1)
    d["turn"] = (d.Close * d.Volume).rolling(20).mean() / 1e7          # INR crore
    d["pos"] = (d.Close - d.Low) / (d.High - d.Low).replace(0, np.nan)  # 1 = closed at the high
    d["ext"] = (d.Close - lvl) / atr                                    # extension above level, ATR
    d["base"] = (d.High.rolling(10).max().shift(1) - d.Low.rolling(10).min().shift(1)) / atr
    s50, s200 = d.Close.rolling(50).mean(), d.Close.rolling(200).mean()
    d["contr"] = tr.rolling(5).mean() / tr.rolling(20).mean()          # < 1 = daily ranges tightening
    brk = ((d.Close > lvl) & (d.vol_x >= p["vol"]) & (d.pos >= 1 - p["top"] / 100) & (d.ext <= p["maxext"]))
    if p["stage"].startswith("Near"):      # coiling just below the level, not broken yet
        sig = (d.Close <= lvl) & (-d.ext <= p["near"]) & (d.contr <= p["contr"])
    elif p["stage"].startswith("Fresh"):   # first close above the level
        sig = brk & (d.Close.shift(1) <= lvl.shift(1))
    else:
        sig = brk
    sig = sig & (d.turn >= p["turn"]) & (d.base <= p["base"])
    if p["trend"]:
        sig &= (s50 > s200) & (s50 > s50.shift(10))
    d["sig"] = sig.fillna(False)
    return d


def run_trades(d, sym, p):
    """Enter next open after a signal; ATR stop, R target, time exit. Stop wins if both hit."""
    O, H, L, C, A = (d[c].values for c in ["Open", "High", "Low", "Close", "atr"])
    F = {f: d[f].values for f in FEATS}
    n, out, busy = len(d), [], -1
    for i in np.flatnonzero(d["sig"].values):
        e = i + 1
        if i <= busy or e >= n:
            continue
        entry, risk = O[e], p["stop_atr"] * A[i]
        if not (np.isfinite(risk) and risk > 0 and entry > 0):
            continue
        stop, tgt, last, ex = entry - risk, entry + p["tgt_r"] * risk, e + p["hold"] - 1, None
        for k in range(e, min(last, n - 1) + 1):
            if L[k] <= stop:
                ex, j = (min(stop, O[k]) if k > e else stop), k
                break
            if H[k] >= tgt:
                ex, j = (max(tgt, O[k]) if k > e else tgt), k
                break
        if ex is None:
            if last >= n:
                continue  # trade still open, outcome unknown
            ex, j = C[last], last
        ret = ex / entry - 1 - 2 * p["cost"] / 1e4
        out.append({"symbol": sym, "date": d.index[i], **{f: F[f][i] for f in FEATS},
                    "ret": ret * 100, "r": ret * entry / risk, "days": j - e + 1})
        busy = j
    return out


def summary(t):
    if len(t) == 0:
        return {"Trades": 0, "Win %": np.nan, "Avg ret %": np.nan, "Avg R": np.nan, "Profit factor": np.nan}
    gl = -t.ret[t.ret <= 0].sum()
    return {"Trades": len(t), "Win %": round((t.ret > 0).mean() * 100, 1), "Avg ret %": round(t.ret.mean(), 2),
            "Avg R": round(t.r.mean(), 2), "Profit factor": round(t.ret[t.ret > 0].sum() / gl, 2) if gl > 0 else np.nan}


def run(symbols, p):
    raw, scan, trades = download(tuple(symbols)), [], []
    for sym in symbols:
        try:
            d = raw[sym + ".NS"].dropna()
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            if p["done_only"] and d.index[-1].date() == now.date() and now.hour * 60 + now.minute < 945:
                d = d.iloc[:-1]  # drop today's unfinished candle (market closes 15:30 IST)
            if len(d) < max(p["lb"], 200) + 20:
                continue
            d = prep(d, p)
            trades += run_trades(d, sym, p)
            r = d.iloc[-1]
            if r.sig:
                ref = r.level if p["stage"].startswith("Near") else r.Close  # buy-above level for setups
                scan.append({"Symbol": sym, "Date": d.index[-1].date(), "Close": round(r.Close, 2),
                             "Level": round(r.level, 2), "To level %": round((r.level / r.Close - 1) * 100, 2),
                             **{f: r[f] for f in FEATS},
                             "Stop": round(ref - p["stop_atr"] * r.atr, 2),
                             "Target": round(ref + p["tgt_r"] * p["stop_atr"] * r.atr, 2)})
        except Exception:
            continue
    return pd.DataFrame(scan), pd.DataFrame(trades)


def live_check(rows):
    """15-min data: is price above the level right now, and is today's volume running ahead of normal
    for this time of day? rows = DataFrame(Symbol, Level)."""
    raw = yf.download([s + ".NS" for s in rows.Symbol], period="10d", interval="15m",
                      group_by="ticker", auto_adjust=True, progress=False, threads=True)
    out = []
    for _, r in rows.iterrows():
        try:
            d = raw[r.Symbol + ".NS"].dropna()
            day = np.array(d.index.date)
            td, past = d[day == day[-1]], d[day != day[-1]]
            t = d.index[-1].time()
            pv = past[np.array(past.index.time) <= t].groupby(past.index.date[np.array(past.index.time) <= t]).Volume.sum().mean()
            out.append({"Symbol": r.Symbol, "LTP": round(td.Close.iloc[-1], 2), "Day high": round(td.High.max(), 2),
                        "Live above level": bool(td.Close.iloc[-1] > r.Level),
                        "Live rel vol": round(td.Volume.sum() / pv, 2) if pv else np.nan,
                        "As of": str(t)[:5]})
        except Exception:
            out.append({"Symbol": r.Symbol})
    return pd.DataFrame(out)


def chain_columns(scan, n):
    s, extra, bar = nse_session(), [], st.progress(0.0, "Fetching option chains...")
    sub = scan.head(n)
    for i, sym in enumerate(sub.Symbol):
        try:
            spot, ch = fetch_chain(s, sym)
            extra.append({"Symbol": sym, **chain_signal(spot, ch)})
        except Exception:
            extra.append({"Symbol": sym})
        bar.progress((i + 1) / len(sub))
        time.sleep(0.6)
    bar.empty()
    return scan.merge(pd.DataFrame(extra), on="Symbol", how="left")


def past_matches(trades, row, mode, same):
    pool = trades[trades.symbol == row.Symbol] if same else trades
    if mode == "Similar patterns" and len(pool) > K:
        sd = trades[FEATS].std().replace(0, 1)
        dist = (((pool[FEATS] - row[FEATS].astype(float)) / sd) ** 2).sum(axis=1)
        pool = pool.loc[dist.nsmallest(K).index]
    return pool


# ----------------------------------------------------------------------- UI
st.set_page_config(page_title="Breakout Scanner", layout="wide")
st.title("Breakout Scanner + Backtest")
c1, c2 = st.columns(2)
uni = c1.selectbox("Universe", [*INDEX, "Custom"])
lb = c2.number_input("Lookback period (sessions)", 10, 250, 55)
vol = c1.number_input("Minimum volume (x avg)", 0.5, 10.0, 1.5, 0.1)
turn = c2.number_input("Min. daily turnover (INR cr.)", 0.0, 1000.0, 1.0, 0.5)
custom = st.text_input("Custom symbols (comma separated)", "RELIANCE,TCS,INFY") if uni == "Custom" else ""
stage = st.radio("Breakout stage", ["Near breakout (setup)", "Fresh breakout (day 1)", "Any breakout"], horizontal=True,
                 help="Near = tight and coiling just under the level (buy-above watchlist). "
                      "Fresh = first close above the level. Any = every close above it.")
done_only = st.checkbox("Use last completed session only (ignore today's unfinished candle)", True)

with st.expander("Backtest settings", True):
    a, b = st.columns(2)
    hold = a.number_input("Holding period (sessions)", 1, 120, 20)
    stop_atr = b.number_input("Stop loss (ATR)", 0.5, 10.0, 2.0, 0.5)
    tgt_r = a.number_input("Profit target (R)", 0.5, 10.0, 2.0, 0.5)
    cost = b.number_input("Trading costs (bps / side)", 0.0, 100.0, 15.0, 1.0)
    mode = a.selectbox("Past pattern matches", ["Similar patterns", "All past signals"])
    same = st.checkbox("Only use each stock's own history")

with st.expander("More filters", True):
    a, b = st.columns(2)
    top = a.number_input("Close in top (% of range)", 5, 100, 35)
    maxext = b.number_input("Maximum extension above level (ATR)", 0.0, 10.0, 1.0, 0.1)
    base = a.number_input("10-session base width (max ATR)", 1.0, 50.0, 8.0, 0.5)
    near = b.number_input("Near stage: max distance below level (ATR)", 0.1, 5.0, 1.0, 0.1)
    contr = a.number_input("Near stage: range contraction (5d / 20d, max)", 0.2, 2.0, 0.9, 0.05)
    trend = st.checkbox("Require rising 50-session average above the 200-session average", True)

use_chain = st.checkbox("Add option-chain confirmation (NSE; may be blocked on cloud servers)")
max_chain = st.slider("Max stocks for option chain", 3, 30, 10) if use_chain else 0

P = dict(lb=lb, vol=vol, turn=turn, hold=hold, stop_atr=stop_atr, tgt_r=tgt_r, cost=cost,
         top=top, maxext=maxext, base=base, trend=trend, stage=stage, done_only=done_only, near=near, contr=contr)

if st.button("Run scan", type="primary"):
    syms = [x.strip().upper() for x in custom.split(",") if x.strip()] if uni == "Custom" else universe(uni)
    with st.spinner(f"Downloading 5y of prices for {len(syms)} stocks and backtesting..."):
        scan, trades = run(syms, P)
    if use_chain and not scan.empty:
        scan = chain_columns(scan, max_chain)
    st.session_state["res"] = (scan, trades, len(syms))
    st.session_state.pop("live", None)

if "res" in st.session_state:
    scan, trades, n = st.session_state["res"]
    st.subheader("Backtest of this setup (all stocks, all past signals)")
    sm = summary(trades)
    for col, (k, v) in zip(st.columns(len(sm)), sm.items()):
        col.metric(k, v)

    st.subheader(f"Candidates: {len(scan)} of {n} stocks")
    if scan.empty:
        st.info("No stock passes all filters on the latest session. Loosen the filters and run again.")
    else:
        if st.button("Live check now (15-min data)"):
            with st.spinner("Fetching intraday data..."):
                st.session_state["live"] = live_check(scan[["Symbol", "Level"]])
        rows = []
        for _, r in scan.iterrows():
            m = summary(past_matches(trades, r, mode, same)) if len(trades) else {}
            rows.append({"Matches": m.get("Trades"), "Hist win %": m.get("Win %"),
                         "Hist avg R": m.get("Avg R"), "Hist avg ret %": m.get("Avg ret %")})
        out = pd.concat([scan.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        if st.session_state.get("live") is not None:
            out = out.merge(st.session_state["live"], on="Symbol", how="left")
        out["pos"] = (out["pos"] * 100).round(0)
        out[["vol_x", "ext", "base"]] = out[["vol_x", "ext", "base"]].round(2)
        out = out.rename(columns={"vol_x": "Vol x avg", "ext": "Ext (ATR)", "base": "Base (ATR)",
                                  "pos": "Close pos %"}).sort_values("Hist avg R", ascending=False)
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", out.to_csv(index=False), "breakouts.csv")
    with st.expander("All backtest trades"):
        st.dataframe(trades, use_container_width=True, hide_index=True)
    st.caption("Entry = next session open. Stop is checked before target within a bar. Uses current index "
               "constituents (survivorship bias) and adjusted prices. Past results do not predict future returns.")
