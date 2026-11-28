"""
NSE F&O Breakout Finder (price/volume breakout + option chain confirmation)

Run:
    pip install streamlit yfinance pandas requests
    streamlit run breakout_finder.py

Educational tool, not investment advice.
"""
import time
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

# Fallback list if NSE's F&O list can't be fetched
FALLBACK = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "AXISBANK", "ITC",
            "LT", "BHARTIARTL", "KOTAKBANK", "TATAMOTORS", "MARUTI", "SUNPHARMA", "BAJFINANCE",
            "HCLTECH", "WIPRO", "ADANIENT", "TATASTEEL", "JSWSTEEL", "ONGC", "NTPC", "POWERGRID",
            "COALINDIA", "M&M", "TITAN", "ULTRACEMCO", "HINDALCO", "DLF", "TRENT"]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/option-chain",
}


# ---------------------------------------------------------------- NSE helpers
def nse_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get("https://www.nseindia.com", timeout=10)  # sets cookies
    return s


@st.cache_data(ttl=3600)
def fno_universe():
    try:
        s = nse_session()
        r = s.get("https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O",
                  timeout=10)
        syms = [d["symbol"] for d in r.json()["data"] if d.get("symbol")]
        syms = [x for x in syms if not x.startswith("NIFTY")]
        return syms or FALLBACK
    except Exception:
        return FALLBACK


def fetch_chain(s, symbol):
    """Returns (spot, DataFrame of strike/ce_oi/ce_chg/pe_oi/pe_chg) for the nearest expiry.
    NSE changes this API now and then; adjust here if it breaks."""
    sym = quote(symbol)
    rows, spot = None, None
    try:  # newer endpoint (needs expiry)
        info = s.get(f"https://www.nseindia.com/api/option-chain-contract-info?symbol={sym}",
                     timeout=10).json()
        expiry = info["expiryDates"][0]
        d = s.get("https://www.nseindia.com/api/option-chain-v3?type=Equity"
                  f"&symbol={sym}&expiry={quote(expiry)}", timeout=10).json()
        rows, spot = d["records"]["data"], d["records"]["underlyingValue"]
    except Exception:
        pass
    if rows is None:  # older endpoint
        d = s.get(f"https://www.nseindia.com/api/option-chain-equities?symbol={sym}",
                  timeout=10).json()["records"]
        spot = d["underlyingValue"]
        exp = d["expiryDates"][0]
        rows = [r for r in d["data"] if r["expiryDate"] == exp]
    out = []
    for r in rows:
        ce, pe = r.get("CE", {}), r.get("PE", {})
        out.append({"strike": r["strikePrice"],
                    "ce_oi": ce.get("openInterest", 0), "ce_chg": ce.get("changeinOpenInterest", 0),
                    "pe_oi": pe.get("openInterest", 0), "pe_chg": pe.get("changeinOpenInterest", 0)})
    return spot, pd.DataFrame(out)


def chain_signal(spot, df, direction):
    """Score how well option-chain data confirms the price breakout (0-3)."""
    pcr = df.pe_oi.sum() / max(df.ce_oi.sum(), 1)
    res = df.loc[df.ce_oi.idxmax(), "strike"]   # biggest call OI = resistance
    sup = df.loc[df.pe_oi.idxmax(), "strike"]   # biggest put OI = support
    near = df[(df.strike > spot * 0.95) & (df.strike < spot * 1.05)]
    ce_chg, pe_chg = near.ce_chg.sum(), near.pe_chg.sum()
    if direction == "Bullish":
        score = (pcr >= 1) + (pe_chg > ce_chg) + (spot > res or ce_chg < 0)
    else:
        score = (pcr <= 0.8) + (ce_chg > pe_chg) + (spot < sup or pe_chg < 0)
    return {"PCR": round(pcr, 2), "Resistance(max CE OI)": res, "Support(max PE OI)": sup,
            "CE OI chg ±5%": int(ce_chg), "PE OI chg ±5%": int(pe_chg), "Chain score /3": int(score)}


# ------------------------------------------------------------ price scanner
@st.cache_data(ttl=300)
def price_scan(symbols, lookback, vol_mult, min_move):
    data = yf.download([s + ".NS" for s in symbols], period="1y", interval="1d",
                       group_by="ticker", auto_adjust=True, progress=False, threads=True)
    res = []
    for sym in symbols:
        try:
            d = data[sym + ".NS"].dropna()
            if len(d) < lookback + 5:
                continue
            last, prev = d.iloc[-1], d.iloc[-2]
            window = d.iloc[-(lookback + 1):-1]
            hi, lo = window.High.max(), window.Low.min()
            avg_vol = window.Volume.mean()
            vr = last.Volume / avg_vol if avg_vol else 0
            chg = (last.Close / prev.Close - 1) * 100
            dma50 = d.Close.rolling(50).mean().iloc[-1]
            direction = None
            if last.Close > hi and vr >= vol_mult and chg >= min_move:
                direction = "Bullish"
            elif last.Close < lo and vr >= vol_mult and chg <= -min_move:
                direction = "Bearish"
            if direction:
                res.append({"Symbol": sym, "Signal": direction, "Close": round(last.Close, 2),
                            "Chg %": round(chg, 2), f"{lookback}D level": round(hi if direction == "Bullish" else lo, 2),
                            "Vol x avg": round(vr, 2), "Above 50DMA": bool(last.Close > dma50)})
        except Exception:
            continue
    return pd.DataFrame(res)


# ---------------------------------------------------------------------- UI
st.set_page_config(page_title="NSE Breakout Finder", layout="wide")
st.title("NSE F&O Breakout Finder")
st.caption("Price + volume breakout scan, confirmed with option chain OI. Educational use only.")

with st.sidebar:
    lookback = st.slider("Breakout lookback (days)", 10, 60, 20)
    vol_mult = st.slider("Min volume vs avg (x)", 1.0, 4.0, 1.5, 0.1)
    min_move = st.slider("Min day move (%)", 0.5, 5.0, 1.0, 0.5)
    use_chain = st.checkbox("Confirm with option chain", True)
    max_chain = st.slider("Max stocks to check on option chain", 3, 30, 15)

if st.button("Run scan", type="primary"):
    universe = fno_universe()
    st.write(f"Scanning {len(universe)} F&O stocks...")
    df = price_scan(tuple(universe), lookback, vol_mult, min_move)
    if df.empty:
        st.info("No breakouts match these filters. Try loosening volume or move thresholds.")
        st.stop()

    if use_chain:
        s = nse_session()
        extra, bar = [], st.progress(0.0, "Fetching option chains...")
        subset = df.head(max_chain)
        for i, r in enumerate(subset.itertuples()):
            try:
                spot, chain = fetch_chain(s, r.Symbol)
                extra.append(chain_signal(spot, chain, r.Signal))
            except Exception:
                extra.append({})
            bar.progress((i + 1) / len(subset))
            time.sleep(0.6)  # be gentle with NSE
        bar.empty()
        df = pd.concat([subset.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
        if "Chain score /3" in df:
            df = df.sort_values("Chain score /3", ascending=False)

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "breakouts.csv")
    st.caption("Chain score: PCR bias + OI change near spot + resistance/support cleared. "
               "3/3 = option writers are backing the move.")
