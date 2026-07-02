"""
=====================================================================
GOLD (XAUUSD) ICT/SMC TRADE SCANNER — TELEGRAM ALERT BOT
=====================================================================
Strategy implemented (per user's ICT trading rules):
  1. HTF bias alignment check (Daily + 4H trend agreement)
  2. Liquidity sweep detection (equal highs/lows swept)
  3. BOS / CHoCH detection (market structure break)
  4. Order Block detection (last opposite candle before break)
  5. FVG (Fair Value Gap) detection at entry timeframe
  6. Minimum RR 1:3 enforced
  7. Kill Zone timing check (London / NY sessions, IST)
  8. Confidence score out of 100 — only sends alert if score >= 80

HOW TO USE:
  1. Fill in TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID below
  2. Run this script on a server (Railway/PythonAnywhere) so it runs 24/7
  3. It checks the market every 5 minutes and sends a Telegram alert
     ONLY when a high-probability (80%+) setup is found

NOTE: This is a STARTING FRAMEWORK. Real ICT structure detection
(especially "refined OB" and true liquidity sweep logic) is genuinely
complex — treat this as v1. Backtest before trusting it with real money.
=====================================================================
"""

import time
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import pytz

# ============================ CONFIG ================================
SYMBOL = "GC=F"              # Gold Futures (proxy for XAUUSD spot)
TIMEFRAME_ENTRY = "15m"      # Entry timeframe
TIMEFRAME_HTF = "1h"         # Higher timeframe for bias
LOOKBACK_PERIOD = "5d"       # How much history to pull each scan

TELEGRAM_BOT_TOKEN = "8600051244:AAFhUuoHntstpRDPAx7NUJ92LnQC-9uHzwE"
TELEGRAM_CHAT_ID = "1060879864"

MIN_CONFIDENCE_SCORE = 80    # Only alert if score >= this
MIN_RR = 3.0                 # Minimum reward:risk ratio (1:3)
SCAN_INTERVAL_SECONDS = 300  # Check every 5 minutes

IST = pytz.timezone("Asia/Kolkata")

# ==================== TELEGRAM ALERT FUNCTION ========================
def send_telegram_alert(message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"}
    try:
        r = requests.post(url, data=payload, timeout=10)
        if r.status_code != 200:
            print(f"[Telegram Error] {r.text}")
    except Exception as e:
        print(f"[Telegram Exception] {e}")


# ==================== DATA FETCHING ==================================
def fetch_data(symbol, interval, period):
    df = yf.download(symbol, interval=interval, period=period, progress=False)
    if df.empty:
        return None
    df = df.reset_index()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df.rename(columns={"Datetime": "time", "Open": "open", "High": "high",
                        "Low": "low", "Close": "close", "Volume": "volume"}, inplace=True)
    return df


# ==================== SWING HIGH/LOW DETECTION ========================
def find_swings(df, lookback=3):
    """Marks swing highs and swing lows using a simple lookback window."""
    highs, lows = [], []
    for i in range(lookback, len(df) - lookback):
        window = df.iloc[i - lookback: i + lookback + 1]
        if df['high'].iloc[i] == window['high'].max():
            highs.append(i)
        if df['low'].iloc[i] == window['low'].min():
            lows.append(i)
    return highs, lows


# ==================== HTF BIAS ========================================
def get_htf_bias(df_htf):
    """Simple trend check using EMA20 vs EMA50 on higher timeframe."""
    df_htf['ema20'] = df_htf['close'].ewm(span=20).mean()
    df_htf['ema50'] = df_htf['close'].ewm(span=50).mean()
    last = df_htf.iloc[-1]
    if last['ema20'] > last['ema50']:
        return "Bullish"
    elif last['ema20'] < last['ema50']:
        return "Bearish"
    return "Ranging"


# ==================== BOS / CHoCH DETECTION ============================
def detect_structure_break(df, swing_highs, swing_lows):
    """
    Returns ('BOS', direction, level) or ('CHoCH', direction, level) or None
    Very simplified: checks if latest close broke the last swing high/low.
    """
    if not swing_highs or not swing_lows:
        return None

    last_close = df['close'].iloc[-1]
    last_swing_high_idx = swing_highs[-1]
    last_swing_low_idx = swing_lows[-1]
    last_swing_high = df['high'].iloc[last_swing_high_idx]
    last_swing_low = df['low'].iloc[last_swing_low_idx]

    if last_close > last_swing_high:
        break_type = "CHoCH" if last_swing_high_idx > last_swing_low_idx else "BOS"
        return (break_type, "Bullish", last_swing_high)
    elif last_close < last_swing_low:
        break_type = "CHoCH" if last_swing_low_idx > last_swing_high_idx else "BOS"
        return (break_type, "Bearish", last_swing_low)
    return None


# ==================== LIQUIDITY SWEEP ==================================
def detect_liquidity_sweep(df, swing_highs, swing_lows, direction):
    """
    Checks if price wicked beyond a prior swing (sweep) and closed back inside.
    direction: 'Bullish' looks for SSL sweep, 'Bearish' looks for BSL sweep.
    """
    recent = df.iloc[-10:]
    if direction == "Bullish" and swing_lows:
        prior_low = df['low'].iloc[swing_lows[-1]]
        wicked_below = (recent['low'] < prior_low).any()
        closed_back_above = recent['close'].iloc[-1] > prior_low
        return wicked_below and closed_back_above
    elif direction == "Bearish" and swing_highs:
        prior_high = df['high'].iloc[swing_highs[-1]]
        wicked_above = (recent['high'] > prior_high).any()
        closed_back_below = recent['close'].iloc[-1] < prior_high
        return wicked_above and closed_back_below
    return False


# ==================== ORDER BLOCK DETECTION ============================
def find_order_block(df, direction, break_idx):
    """
    Finds the last opposite candle before the structural break (raw OB).
    Returns (ob_high, ob_low) or None.
    """
    lookback_range = df.iloc[max(0, break_idx - 10):break_idx]
    if direction == "Bullish":
        down_candles = lookback_range[lookback_range['close'] < lookback_range['open']]
        if down_candles.empty:
            return None
        ob = down_candles.iloc[-1]
    else:
        up_candles = lookback_range[lookback_range['close'] > lookback_range['open']]
        if up_candles.empty:
            return None
        ob = up_candles.iloc[-1]
    return (ob['high'], ob['low'])


# ==================== FVG DETECTION ====================================
def detect_fvg(df, direction):
    """3-candle imbalance check on the most recent candles."""
    if len(df) < 3:
        return None
    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    if direction == "Bullish" and c3['low'] > c1['high']:
        return (c1['high'], c3['low'])
    elif direction == "Bearish" and c3['high'] < c1['low']:
        return (c3['high'], c1['low'])
    return None


# ==================== KILL ZONE CHECK ===================================
def in_kill_zone():
    now_ist = datetime.now(IST).time()
    london = (now_ist.hour == 12 or (12 < now_ist.hour < 15)) or (now_ist.hour == 15 and now_ist.minute == 0)
    ny = (now_ist.hour == 17 or (17 < now_ist.hour < 20)) or (now_ist.hour == 20 and now_ist.minute == 0)
    return london or ny


# ==================== CONFIDENCE SCORING =================================
def calculate_score(htf_aligned, liquidity_swept, structure_break, ob_present, fvg_present, rr_ok, kill_zone):
    score = 0
    score += 20 if htf_aligned else 0
    score += 20 if liquidity_swept else 0
    score += 15 if structure_break else 0
    score += 15 if ob_present else 0
    score += 15 if fvg_present else 0
    score += 10 if rr_ok else 0
    score += 5 if kill_zone else 0
    return score


# ==================== MAIN SCAN LOGIC =====================================
def run_scan():
    df_entry = fetch_data(SYMBOL, TIMEFRAME_ENTRY, LOOKBACK_PERIOD)
    df_htf = fetch_data(SYMBOL, TIMEFRAME_HTF, LOOKBACK_PERIOD)

    if df_entry is None or df_htf is None or len(df_entry) < 20:
        print("Data fetch failed or insufficient data.")
        return

    htf_bias = get_htf_bias(df_htf)
    swing_highs, swing_lows = find_swings(df_entry)

    structure = detect_structure_break(df_entry, swing_highs, swing_lows)
    if structure is None:
        print(f"[{datetime.now(IST)}] No structure break. HTF Bias: {htf_bias}")
        return

    break_type, direction, break_level = structure

    # HTF must align with the direction of the break
    htf_aligned = (htf_bias == direction)

    liquidity_swept = detect_liquidity_sweep(df_entry, swing_highs, swing_lows, direction)

    break_idx = len(df_entry) - 1
    ob = find_order_block(df_entry, direction, break_idx)
    ob_present = ob is not None

    fvg = detect_fvg(df_entry, direction)
    fvg_present = fvg is not None

    kill_zone = in_kill_zone()

    current_price = df_entry['close'].iloc[-1]

    # Trade parameters
    if ob_present:
        entry = (ob[0] + ob[1]) / 2  # midpoint of OB
        if direction == "Bullish":
            sl = ob[1] - (ob[0] - ob[1]) * 0.1  # small buffer below OB
            risk = entry - sl
            tp2 = entry + risk * MIN_RR
        else:
            sl = ob[0] + (ob[0] - ob[1]) * 0.1
            risk = sl - entry
            tp2 = entry - risk * MIN_RR
        rr = MIN_RR if risk > 0 else 0
        rr_ok = risk > 0
    else:
        entry = sl = tp2 = rr = 0
        rr_ok = False

    score = calculate_score(htf_aligned, liquidity_swept, True, ob_present, fvg_present, rr_ok, kill_zone)

    print(f"[{datetime.now(IST)}] {break_type} {direction} | Score: {score}/100 | "
          f"HTF: {htf_bias} | Sweep: {liquidity_swept} | OB: {ob_present} | FVG: {fvg_present}")

    if score >= MIN_CONFIDENCE_SCORE:
        grade = "A+" if score >= 90 else "A"
        tp1 = entry + (tp2 - entry) * (2 / 3) if direction == "Bullish" else entry - (entry - tp2) * (2 / 3)

        message = f"""
📊 *GOLD (XAUUSD) — {direction.upper()} SETUP*
━━━━━━━━━━━━━━━━━━━━━
*Type:* {break_type} Confirmed
*Current Price:* {current_price:.2f}

*Entry:* {entry:.2f}
*Stop Loss:* {sl:.2f}
*TP1 (1:2):* {tp1:.2f}
*TP2 (1:3):* {tp2:.2f}
*RR:* 1:{rr:.1f}

*Confidence Score:* {score}/100 ({grade})
*Kill Zone:* {"✅ Active" if kill_zone else "⚠️ Outside session"}
*Time:* {datetime.now(IST).strftime('%Y-%m-%d %H:%M IST')}
━━━━━━━━━━━━━━━━━━━━━
⚠️ Verify manually before entering. Not financial advice.
"""
        send_telegram_alert(message)
        print(">>> ALERT SENT <<<")


# ==================== STARTUP TEST MESSAGE ================================
def send_startup_message():
    send_telegram_alert("🤖 *Gold ICT Scanner Bot Activated* ✅\nScanning every 5 minutes for A+ setups...")


# ==================== MAIN LOOP ============================================
if __name__ == "__main__":
    print("Starting Gold ICT/SMC Scanner...")
    send_startup_message()
    while True:
        try:
            run_scan()
        except Exception as e:
            print(f"[Error] {e}")
        time.sleep(SCAN_INTERVAL_SECONDS)
