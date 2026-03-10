import json
import zlib
import gzip
import copy
import os
import queue
import warnings
import logging
import math
import base64
import io
import uuid
import random
import threading
import traceback
from time import sleep
from itertools import chain
from enum import Enum, auto
from collections import deque, defaultdict
from typing import Dict, Any, Tuple, Union, List, Optional
from dataclasses import dataclass
# datetime imports — single authoritative import; 'time' aliased to avoid
# collision with the 'time as tm' module imported below.
from datetime import datetime, date, timedelta, timezone, time as dt_time

import asyncio
from asyncio import Lock
import time as tm

import pandas as pd
import numpy as np
import pytz
import aiohttp
import requests
import certifi                       # Vital for SSL fix
import joblib
import dns.resolver

from google.cloud.firestore_v1.base_query import FieldFilter
import firebase_admin
from firebase_admin import credentials, firestore
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from motor.motor_asyncio import AsyncIOMotorClient

from metaapi_cloud_sdk import MetaApi, SynchronizationListener
from metaapi_cloud_sdk.metaapi.models import (
    MetatraderSymbolPrice, MetatraderCandle, MetatraderTick,
    MetatraderBook, MarketDataSubscription, MarketDataUnsubscription,
)

from sklearn.linear_model import SGDClassifier, Perceptron
from sklearn.utils.class_weight import compute_class_weight
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from hmmlearn.hmm import GaussianHMM

# Containerised servers (Heroku, Railway, Render) report 0 physical cores
# to joblib/loky, crashing hmmlearn before training starts.
# This must be set at import time — before any joblib call is made.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


# ── JSON SERIALISATION SAFETY ─────────────────────────────────────────────────
# Single module-level encoder used by ALL json.dumps calls throughout the file.
# Prevents "Object of type X is not JSON serializable" errors caused by:
#   • numpy.bool_ / numpy.int64 / numpy.float64 sneaking in via feats.get()
#   • numpy.ndarray from weight vectors or feature lists
#   • deque objects in nested state dicts
#   • pandas Timestamp from bar index access
#   • MetatraderBook or other SDK objects leaking through **entry spreads
class _JsonSafe(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_):           return bool(obj)
        if isinstance(obj, np.integer):         return int(obj)
        if isinstance(obj, np.floating):        return float(obj)
        if isinstance(obj, np.ndarray):         return obj.tolist()
        if isinstance(obj, deque):              return list(obj)
        if isinstance(obj, (pd.Timestamp, datetime, date)): return str(obj)
        if isinstance(obj, bytes):              return obj.decode("utf-8", errors="replace")
        # Catch-all: any unknown object becomes its string repr rather than crashing
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


def _require_env(name: str) -> str:
    """Fetch a required environment variable or raise a clear error at startup."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{name}' is not set. "
            "Please add it to your .env file or deployment config."
        )
    return value

Token      = _require_env("METAAPI_TOKEN")
Account_id = _require_env("METAAPI_ACCOUNT_ID")
# Define missing variables for historical data fetching
time_frame1 = "1m"  # example: 1-minute candles
time_frame15= "15m"
time_frame5= "5m"
page_1 = 1        # number of pages to fetch




last_message_time = {}

async def notify_admin(message: str):
    """
    Core Async Logic: Handles the network request and cooldown.
    """
    bot_token = _require_env("TELEGRAM_BOT_TOKEN")
    # Comma-separated list of chat IDs, e.g. "6084626963,1234567890"
    chat_ids = [cid.strip() for cid in _require_env("TELEGRAM_CHAT_IDS").split(",")]
    
    # Use UTC for consistency in 2026 standards
    current_time = datetime.now(timezone.utc)

    # Cooldown Logic
    if message in last_message_time:
        if (current_time - last_message_time[message]) < timedelta(minutes=20):
            return

    # Prune stale entries older than 60 minutes to prevent unbounded memory growth
    stale_keys = [
        k for k, t in last_message_time.items()
        if (current_time - t) > timedelta(minutes=60)
    ]
    for k in stale_keys:
        del last_message_time[k]

    async with aiohttp.ClientSession() as session:
        for chat_id in chat_ids:
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            payload = {"chat_id": chat_id, "text": message}
            try:
                # POST is more robust than GET for messaging
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status != 200:
                        print(f"Telegram Error {response.status}: {await response.text()}")
            except Exception as e:
                print(f"Async Telegram Exception: {e}")

    last_message_time[message] = current_time

def send_notification(message: str):
    """
    Bridge Wrapper: The "Safe" entry point. 
    Detects if we are in an async context or a sync one.
    """
    try:
        try:
            # Check for an active loop (e.g., inside a trading bot)
            loop = asyncio.get_running_loop()
            loop.create_task(notify_admin(message))
        except RuntimeError:
            # No loop is running (e.g., during script startup/config)
            asyncio.run(notify_admin(message))
    except Exception as e:
        print(f"Failed to trigger notification: {e}")

    

# --- CONFIGURATION ---


# -------------------------
# Timeframe Mapping
# -------------------------
TIMEFRAME_TO_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
}

MAX_CANDLES = 5000

# -------------------------
# UPDATED: MultiSymbolListener
# -------------------------
class MultiSymbolListener(SynchronizationListener):
    def __init__(self, symbol_builders_map):
        super().__init__()
        self.symbol_builders_map = symbol_builders_map
        print(f"Listener initialized for symbols: {list(self.symbol_builders_map.keys())}")

    async def on_symbol_price_updated(self, instance_index, price):
        await self._process_update(price)

    async def on_symbol_prices_updated(self, account_id, price, *args, **kwargs):
        if isinstance(price, list):
            for p in price:
                await self._process_update(p)
        else:
            await self._process_update(price)

    async def _process_update(self, price_data):
        try:
            symbol = price_data.get("symbol") if isinstance(price_data, dict) else getattr(price_data, 'symbol', None)
            if not symbol or symbol not in self.symbol_builders_map:
                return

            bid = float(price_data.get("bid", 0)) if isinstance(price_data, dict) else float(getattr(price_data, 'bid', 0))
            if bid <= 0:
                return

            raw_time = price_data.get("time") if isinstance(price_data, dict) else getattr(price_data, 'time', None)
            tick_time = pd.to_datetime(raw_time, utc=True)

            # AUDIT FIX: builder.update is now async, so we MUST await it
            for builder in self.symbol_builders_map[symbol].values():
                await builder.update(tick_time, bid)

        except Exception:
            traceback.print_exc()

# -------------------------
# UPDATED: Candle Builder
# -------------------------
class CandleBuilder:
    def __init__(self, symbol, timeframe_sec, db_client=None, maxlen=MAX_CANDLES):
        self.symbol = symbol
        self.tf = timeframe_sec
        self.db = db_client
        self.current = None
        self.candles = deque(maxlen=maxlen)
        self.MAX_TICK_DEVIATION = 0.05
        
        # INSTRUCTOR NOTE: You CANNOT 'await' inside __init__. 
        # You must call 'await builder.load_from_firestore()' 
        # immediately after creating this object in your startup loop.

    # AUDIT FIX: This must be async to allow the database save to be awaited
    async def update(self, tick_time, price):
        price = float(price)
        tick_dt = tick_time.to_pydatetime() if isinstance(tick_time, pd.Timestamp) else tick_time
        bucket = int(tick_dt.timestamp()) // self.tf * self.tf

        if self.current is None:
            self._start_new_candle(bucket, price)
            return

        if bucket > self.current["bucket"]:
            self.candles.append(self.current)
            
            # AUDIT FIX: Check None and AWAIT the async save
            if self.db is not None:
                await self.save_to_firestore()
                
            print(f" >> [CANDLE CLOSED] {self.symbol} {self.tf}s | Close: {self.current['close']:.5f}")
            self._start_new_candle(bucket, price)
            return

        if bucket == self.current["bucket"]:
            deviation = abs(price - self.current["open"]) / self.current["open"]
            #if deviation > self.MAX_TICK_DEVIATION:
                #return

            if price > self.current["high"]: self.current["high"] = price
            if price < self.current["low"]: self.current["low"] = price
            self.current["close"] = price
            self.current["tickVolume"] += 1
            return

    def _start_new_candle(self, bucket, price):
        self.current = {
            "bucket": bucket,
            "time": datetime.fromtimestamp(bucket, tz=timezone.utc).isoformat(),
            "open": price, "high": price, "low": price, "close": price,
            "tickVolume": 1,
        }

    # AUDIT FIX: Changed from 'def' to 'async def'
    async def save_to_firestore(self):
        if self.db is None or not self.candles:
            return
        try:
            data_to_save = list(self.candles)[-5000:]
            json_data = json.dumps(data_to_save, cls=_JsonSafe)
            compressed_data = zlib.compress(json_data.encode("utf-8"))
            
            # Motor call properly awaited
            await self.db.candle_cache.update_one(
                {"_id": f"{self.symbol}_{self.tf}"},
                {
                    "$set": {
                        "data": compressed_data,
                        "last_updated": datetime.now(timezone.utc),
                    }
                },
                upsert=True
            )
        except Exception as e:
            print(f"!!! MongoDB Save Error [{self.symbol}]: {e}")

    # AUDIT FIX: Changed from 'def' to 'async def'
    async def load_from_firestore(self):
        if self.db is None:
            return
        try:
            # Motor call properly awaited
            doc = await self.db.candle_cache.find_one({"_id": f"{self.symbol}_{self.tf}"})
            
            if doc:
                compressed_data = doc.get("data")
                json_data = zlib.decompress(compressed_data).decode("utf-8")
                self.candles = deque(json.loads(json_data), maxlen=MAX_CANDLES)
                print(f"    [DB LOAD] {self.symbol}: Restored {len(self.candles)} candles.")
        except Exception as e:
            print(f"!!! MongoDB Load Error [{self.symbol}]: {e}")

    def get_df(self, include_current=True):
        data = list(self.candles)
        if include_current and self.current:
            data.append(self.current)
        if not data:
            return None
        df = pd.DataFrame(data)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.set_index("time", inplace=True)
        return df

# -------------------------
# Hybrid DataFrame Logic (No changes needed as it doesn't use DB)
# -------------------------
#def get_hybrid_df(df_hist, builder, limit=600, include_current=True):
#    df_live = builder.get_df(include_current=include_current)
#    if df_hist is None or df_hist.empty:
#        return df_live.tail(limit) if df_live is not None else pd.DataFrame()
#    if df_live is None or df_live.empty:
#        return df_hist.tail(limit)

#    last_hist_time = df_hist.index[-1]
#    df_live_new = df_live[df_live.index >= last_hist_time]

#    if df_live_new.empty:
#        return df_hist.tail(limit)

#    df = pd.concat([df_hist, df_live_new])
#    return df.drop_duplicates(keep="last").tail(limit)

#def get_hybrid_df(df_hist, builder, limit=1000, include_current=True):
#    df_live = builder.get_df(include_current=include_current)
#    if df_hist is None or df_hist.empty:
#        return df_live.tail(limit) if df_live is not None else pd.DataFrame()
#    if df_live is None or df_live.empty:
#        return df_hist.tail(limit)

#    last_hist_time = df_hist.index[-1]
#    df_live_new = df_live[df_live.index >= last_hist_time]

#    if df_live_new.empty:
#        return df_hist.tail(limit)

#    df = pd.concat([df_hist, df_live_new])
#    
#    # ✅ FIX: Deduplicate by timestamp index to prevent 'slice indices' crash
#    df = df[~df.index.duplicated(keep="last")]
#    
#    return df.tail(limit)
    
def get_hybrid_df(df_hist, builder, limit=2000, include_current=True):
    # 1. Get your trusted DB candles + currently forming candle
    df_live = builder.get_df(include_current=include_current)
    
    if df_hist is None or df_hist.empty:
        return df_live.tail(limit) if df_live is not None else pd.DataFrame()
    if df_live is None or df_live.empty:
        return df_hist.tail(limit)

    # 2. Combine them. We put df_hist FIRST so that df_live (your data) 
    # stays at the end of the list for deduplication.
    df = pd.concat([df_hist, df_live])
    
    # 3. Sort by time (Crucial for EMA calculations)
    df.sort_index(inplace=True)
    
    # 4. Deduplicate: if a timestamp exists in both, 'keep="last"' 
    # ensures your DB/Live candle wins over the MetaApi candle.
    df = df[~df.index.duplicated(keep="last")]
    
    return df.tail(limit)
    


async def wait_for_position(symbol, terminal_state, connection=None, retries=20, delay=1):
    """
    Waits for a position to appear in terminal_state after an order is placed.

    Two-stage approach:
    1. Poll terminal_state.positions (fast, streaming cache) up to retries×delay seconds.
    2. If still not found and a connection is provided, query the broker directly
       via connection.get_positions() — bypasses the streaming cache entirely and
       does a live round-trip to the broker. This catches the case where the
       streaming event is delayed or dropped but the position is real.
    """
    # Stage 1 — poll streaming cache (retries=20 → up to 20 seconds)
    for attempt in range(retries):
        all_positions = terminal_state.positions
        if all_positions:
            target = [
                p for p in all_positions
                if (p.get('symbol') if isinstance(p, dict) else getattr(p, 'symbol', None)) == symbol
            ]
            if target:
                return target
        await asyncio.sleep(delay)

    # Stage 2 — streaming cache missed it; query broker directly
    if connection is not None:
        try:
            print(f"[POSITION] {symbol}: streaming state empty after {retries}s — querying broker directly.")
            live_positions = await connection.get_positions()
            if live_positions:
                target = [
                    p for p in live_positions
                    if (p.get('symbol') if isinstance(p, dict) else getattr(p, 'symbol', None)) == symbol
                ]
                if target:
                    await notify_admin(
                        f"⚠️ {symbol}: Position found via direct broker query (streaming delayed). "
                        f"Trade is live and will now be tracked normally."
                    )
                    return target
        except Exception as e:
            print(f"[POSITION] {symbol}: direct broker query failed: {e}")

    return []




async def create_order_with_retry(order_func, retries=5, delay=2,
                                   symbol=None, terminal_state=None, client_id=None):
    """
    Places a market order with retry logic that is safe against network failures.

    Returns
    -------
    list[dict] | True | False
      - list of position dicts : order confirmed and positions visible (Layer 2 check).
      - True                   : order confirmed via normal API success response.
      - False                  : all retries exhausted or terminal broker error.

    Callers MUST handle all three cases::

        result = await create_order_with_retry(...)
        if result is False:
            # order failed
        elif isinstance(result, list):
            positions = result      # already have position data, skip wait_for_position
        else:
            # result is True — normal success path, call wait_for_position
    """
    for attempt in range(retries):
        # Before every retry (not the very first attempt), check whether the
        # previous attempt actually filled despite throwing an exception.
        # If a position already exists for this symbol, return it directly —
        # the caller can use it immediately for trade tracking.
        if attempt > 0 and terminal_state is not None and symbol is not None:
            await asyncio.sleep(delay)   # give streaming state time to update
            existing = [
                p for p in (terminal_state.positions or [])
                if (p.get('symbol') if isinstance(p, dict) else getattr(p, 'symbol', None)) == symbol
            ]
            if existing:
                print(f"[ORDER] {symbol}: position detected after attempt {attempt} — order already filled, stopping retries.")
                await notify_admin(
                    f"✅ {symbol}: Order confirmed on attempt {attempt} "
                    f"(position visible after network recovery). Tracking resumed."
                )
                # Return the position list directly — caller skips wait_for_position
                return existing

        try:
            result = await order_func()
            if result is not None:
                return True
        except Exception as e:
            err_str = str(e)
            # Log full error details — MetaApi validation errors contain
            # extra info in e.details that str(e) alone doesn't show.
            details = getattr(e, 'details', None) or getattr(e, 'message', None)
            detail_str = f" | details: {details}" if details else ""
            print(f"Order attempt {attempt + 1} failed: {err_str}{detail_str}")

            # If the broker explicitly rejected the order (not a network issue),
            # there is no point retrying — the error is deterministic.
            TERMINAL_ERRORS = [
                "not enough money", "insufficient funds", "invalid volume",
                "invalid price", "market closed", "trade disabled",
                "invalid stops", "TRADE_RETCODE_REJECT",
            ]
            if any(t in err_str.lower() for t in TERMINAL_ERRORS):
                await notify_admin(f"❌ Order rejected (terminal error, no retry): {err_str[:200]}")
                return False

            await notify_admin(f"Order attempt {attempt + 1} failed: {err_str[:200]}")

        if attempt < retries - 1:
            await asyncio.sleep(delay)

    return False

   
class AdaptiveVolume:
    def __init__(self, init_cap_factor=20, expand_factors=None):
        self.init_cap_factor   = init_cap_factor
        self.expand_factors    = expand_factors if expand_factors is not None else [5, 4, 3, 2]
        self.current_factor_idx = -1
        self.initial_cap       = None
        self.current_cap       = None
        self.last_drawdown_pct = 0.0   # cached for confidence threshold tightening

    def get_drawdown_pct(self) -> float:
        """Return cached drawdown fraction for confidence threshold tightening in get_signal."""
        return self.last_drawdown_pct

    async def min_vol(self, terminal_state, symbol, entry_price=None, sl_price=None, current_atr=None):
        try:
            bal  = await balance(terminal_state)
            spec = terminal_state.specification(symbol)

            if spec is None:
                return None

            # SDK always returns spec as a dict with camelCase keys
            min_vol_val = spec["minVolume"]
            max_vol_val = spec["maxVolume"]

            # --- Step 1: First time: set cap
            if self.initial_cap is None:
                self.initial_cap = bal * self.init_cap_factor
                self.current_cap = self.initial_cap

            # --- Step 2: Adaptive cap expansion and contraction
            # Expand logic: move to next factor if balance is healthy
            if bal >= 0.5 * self.current_cap:
                if self.current_factor_idx < len(self.expand_factors) - 1:
                    self.current_factor_idx += 1
                    factor = self.expand_factors[self.current_factor_idx]
                    self.current_cap = bal * factor

            # Contract logic: move to previous factor if balance drops too low
            elif bal < 0.2 * self.current_cap:
                if self.current_factor_idx > 0:
                    self.current_factor_idx -= 1
                    factor = self.expand_factors[self.current_factor_idx]
                    self.current_cap = bal * factor
                elif self.current_factor_idx == 0:
                    self.current_factor_idx = -1
                    self.current_cap = self.initial_cap

            # --- Step 3: Balance-based scale (0.0 → 1.0)
            cap   = max(self.current_cap, 1e-9)   # prevent ZeroDivisionError
            scale = min(bal / cap, 1)

            # Cache drawdown for confidence threshold tightening in get_signal.
            # Approximate: how far is balance below initial_cap.
            if self.initial_cap and self.initial_cap > 0:
                self.last_drawdown_pct = max(0.0, 1.0 - (bal / self.initial_cap))
            else:
                self.last_drawdown_pct = 0.0

            # --- Step 4: Stop-distance scaling
            if entry_price is not None and sl_price is not None and current_atr is not None:
                stop_distance = abs(entry_price - sl_price)
                reference_stop = current_atr          # 1 ATR = neutral reference
                if stop_distance > 0 and reference_stop > 0 and sl_price != 0.0:
                    stop_factor = reference_stop / stop_distance
                    stop_factor = min(stop_factor, 2.0)
                    scale = min(scale * stop_factor, 1.0)
                    print(
                        f"[VOLUME] {symbol}: stop={stop_distance:.5f} "
                        f"ref_atr={reference_stop:.5f} factor={stop_factor:.3f} "
                        f"final_scale={scale:.3f}"
                    )

            # --- Final: map scale onto the symbol's actual lot range
            vol = min_vol_val + (max_vol_val - min_vol_val) * scale

            return max(min_vol_val, min(vol, max_vol_val))

        except Exception as e:
            print(f"error {e} encountered for {symbol}")
            return None

# --- Per-symbol volume managers: each symbol gets its own AdaptiveVolume
# instance so that a loss on one symbol does not contract volume on others.
_volume_managers: Dict[str, AdaptiveVolume] = {}

def _get_volume_manager(symbol: str) -> AdaptiveVolume:
    """Return (creating if needed) the per-symbol AdaptiveVolume instance."""
    if symbol not in _volume_managers:
        _volume_managers[symbol] = AdaptiveVolume()
    return _volume_managers[symbol]

async def calculate_trade_volume_1(terminal_state, symbol, entry_price=None, sl_price=None, current_atr=None):
    return await _get_volume_manager(symbol).min_vol(
        terminal_state, symbol,
        entry_price=entry_price, sl_price=sl_price, current_atr=current_atr
    )

def get_decimal_places_for_volume(volume_step):
    return len(str(volume_step).split(".")[1]) if '.' in str(volume_step) else 0

async def balance(terminal_state):
    try:
        acc_info = terminal_state.account_information
        if isinstance(acc_info, dict):
            return acc_info.get("balance", 0.0)
        return getattr(acc_info, "balance", 0.0)
    except Exception as e:
        print(f"Error retrieving balance: {str(e)}")
        return 0.0




async def close_position_with_retry(position_id, connection, symbol, retries=5, delay=2):
    for attempt in range(retries):
        try:
            result = await connection.close_position(position_id)
            # MetaAPI returns None or an empty dict on success in some SDK versions.
            # Treat any non-exception return as a successful close to avoid retrying
            # a position that is already gone — which would cause a freeze.
            await notify_admin(f"{symbol}: Successfully closed position {position_id}")
            return "closed"
        except Exception as e:
            err = str(e)
            print(f"{symbol}: Close position attempt {attempt + 1} failed: {e}")
            if "Position not found" in err or "position not found" in err.lower() or "TRADE_RETCODE_NO_CHANGES" in err:
                await notify_admin(f"{symbol}: Position {position_id} not found — already closed.")
                return "closed"
            await notify_admin(f"{symbol}: Close position attempt {attempt + 1} failed: {e}")
        await asyncio.sleep(delay)
    await notify_admin(f"{symbol}: Failed to close position {position_id} after {retries} attempts.")
    return False

async def wait_until_next_minute_interval(second):
    # Use UTC so the interval aligns with candle timestamps regardless of server timezone.
    current_seconds = datetime.now(timezone.utc).second
    seconds_until_next_interval = (second - (current_seconds % second)) % second
    if seconds_until_next_interval > 0:
        await asyncio.sleep(seconds_until_next_interval)

     

def atr_sma(tr: pd.Series, period: int) -> pd.Series:
    """
    MetaTrader default ATR = SMA of True Range.
    """
    return tr.rolling(window=period).mean()


def ema_mql5(series: np.ndarray, period: int) -> np.ndarray:
    """
    Exact MQL5-style EMA:
      - alpha = 2 / (period + 1)
      - seed at series[period]
      - ema[i] = series[i] * alpha + ema[i-1] * (1 - alpha)
    """
    n = len(series)
    ema = np.zeros(n, dtype=float)
    alpha = 2.0 / (period + 1.0)

    # seed at the first EMA point
    ema[period] = series[period]
    # recursive smoothing
    for i in range(period + 1, n):
        ema[i] = series[i] * alpha + ema[i - 1] * (1.0 - alpha)
    return ema

def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    MQL5-equivalent ADX in Python/pandas, with safe division to avoid NaNs.
    Returns df with '+DI', '-DI', and 'ADX' columns.
    """
    high  = df['high'].values
    low   = df['low'].values
    close = df['close'].values
    n     = len(df)

    # raw buffers
    plus_dm_raw  = np.zeros(n)
    minus_dm_raw = np.zeros(n)
    tr_raw       = np.zeros(n)
    pd_raw       = np.zeros(n)
    nd_raw       = np.zeros(n)

    # 1) Raw +DM, -DM, TR, PD, ND
    for i in range(1, n):
        up = max(high[i] - high[i-1], 0.0)
        dn = max(low[i-1]  - low[i],   0.0)
        if up > dn:
            dn = 0.0
        elif dn > up:
            up = 0.0
        else:
            up = dn = 0.0

        plus_dm_raw[i]  = up
        minus_dm_raw[i] = dn

        tr = max(
            high[i] - low[i],
            abs(high[i] - close[i-1]),
            abs(low[i]  - close[i-1])
        )
        tr_raw[i] = tr

        if tr != 0.0:
            pd_raw[i] = 100.0 * up / tr
            nd_raw[i] = 100.0 * dn / tr
        # else they remain zero

    # 2) Smooth PD, ND, TR with true EMA
    pdi_sm = ema_mql5(pd_raw, period)
    ndi_sm = ema_mql5(nd_raw, period)
    tr_sm  = ema_mql5(tr_raw, period)

    # 3) DX
    dx_raw = np.zeros(n)
    for i in range(period, n):
        denom = (pdi_sm[i] + ndi_sm[i])
        if denom != 0.0:
            dx_raw[i] = abs(pdi_sm[i] - ndi_sm[i]) / denom * 100.0
        # else stays zero

    # 4) ADX (EMA of DX)
    adx = ema_mql5(dx_raw, period)

    # 5) +DI and -DI with safe division
    plus_di  = np.zeros(n)
    minus_di = np.zeros(n)
    # only divide where tr_sm > 0
    mask = tr_sm > 0.0
    plus_di[mask]  = 100.0 * pdi_sm[mask] / tr_sm[mask]
    minus_di[mask] = 100.0 * ndi_sm[mask] / tr_sm[mask]
    # elsewhere they remain zero

    # 6) Assemble output
    out = df.copy()
    out['+DI'] = plus_di
    out['-DI'] = minus_di
    out['ADX'] = adx
    return out






def compute_indicators(
    data: pd.DataFrame,
    window: int = 14,
    macd_fast: int = 20,
    macd_slow: int = 200,
    macd_signal: int = 9
) -> pd.DataFrame:
    high, low, close = data['high'], data['low'], data['close']
    prev_close = close.shift(1)

    # True Range & ATR (MT5-style: SMA)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = atr_sma(tr, window)
    data['ATR'] = atr
    data['NATR'] = atr / close * 100

    # ADX
    data = calculate_adx(data)

    # EMAs via MQL5-style
    for span in (8, 9, 10, 20, 50, 100, 200):
        data[f'ema{span}'] = ema_mql5(close.values, span)

    # RSI & RSI-EMAs
    delta = close.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    alpha = 1 / window
    avg_gain = pd.Series(gain, index=data.index).ewm(alpha=alpha, adjust=False).mean()
    avg_loss = pd.Series(loss, index=data.index).ewm(alpha=alpha, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    data[f'RSI_{window}'] = 100 - (100 / (1 + rs))
    for span in (10, 20):
        data[f'rsi_ema_{span}'] = ema_mql5(data[f'RSI_{window}'].values, span)

    # EMA Slope (20-period EMA)
    data['EMA_Slope'] = np.append([0], np.diff(data['ema20']))

    # Volatility Bucket (5-quantile bucket of ATR)
    # 🔧 FIX: Properly handle pd.qcut result to maintain DataFrame compatibility
    atr_filled = data['ATR'].bfill()
    if len(atr_filled) >= 5 and atr_filled.nunique() >= 5:
        try:
            vol_bucket = pd.qcut(
                atr_filled,
                q=5,
                labels=False,
                duplicates='drop'
            )
            # 🔧 KEY FIX: Ensure proper alignment and convert to numpy then back to Series
            data['Vol_Bucket'] = pd.Series(vol_bucket.values, index=data.index, dtype=int)
        except Exception:
            # Fallback if qcut fails
            data['Vol_Bucket'] = 0
    else:
        data['Vol_Bucket'] = 0

    return data





def detect_rsi_divergence(
    df,
    rsi_col="RSI_14",
    swing_windows=2
):
    """
    Detects the most recent regular and hidden RSI divergences between the last two swing pivots.

    Returns one of:
      - "regular_bullish"
      - "regular_bearish"
      - "hidden_bullish"
      - "hidden_bearish"
      - None if no divergence found.
    """
    if isinstance(swing_windows, int):
        swing_windows = [swing_windows]

    lows, highs = df['low'], df['high']

    for swing_window in swing_windows:
        # need at least two pivots: window on each side + 1 extra bar
        if len(df) < (2 * swing_window + 2):
            continue

        # 1) identify strict pivots
        swing_low  = (lows < lows.shift(1))   & (lows < lows.shift(-1))
        swing_high = (highs > highs.shift(1)) & (highs > highs.shift(-1))
        pivots = df[(swing_low | swing_high)].dropna(subset=[rsi_col])
        if len(pivots) < 2:
            continue

        # 2) grab last two pivots
        prev_idx, recent_idx = pivots.index[-2], pivots.index[-1]
        low_prev   = swing_low.loc[prev_idx]
        low_recent = swing_low.loc[recent_idx]

        price_prev   = df.at[prev_idx,   'low']  if low_prev   else df.at[prev_idx,   'high']
        price_recent = df.at[recent_idx, 'low']  if low_recent else df.at[recent_idx, 'high']

        rsi_prev   = df.at[prev_idx,   rsi_col]
        rsi_recent = df.at[recent_idx, rsi_col]

        # Regular Bullish:  price LL + RSI HL
        if low_recent and low_prev \
           and price_recent < price_prev \
           and rsi_recent   > rsi_prev:
            return "regular_bullish"

        # Regular Bearish: price HH + RSI LH
        if (not low_recent) and (not low_prev) \
           and price_recent > price_prev \
           and rsi_recent   < rsi_prev:
            return "regular_bearish"

        # Hidden Bullish:  price HL + RSI LL
        if low_recent and low_prev \
           and price_recent > price_prev \
           and rsi_recent   < rsi_prev:
            return "hidden_bullish"

        # Hidden Bearish: price LH + RSI HH
        if (not low_recent) and (not low_prev) \
           and price_recent < price_prev \
           and rsi_recent   > rsi_prev:
            return "hidden_bearish"

    return None




def identify_swing_points(data):
    data = data.copy()
    """
    Identify swing highs and swing lows in the DataFrame using rolling windows.

    Parameters:
    data (DataFrame): The DataFrame containing OHLC data.

    Returns:
    DataFrame: Updated DataFrame with 'Swing_High' and 'Swing_Low' columns.
    """
    data['Swing_High'] = (
        (data['high'] > data['high'].shift(3)) & 
        (data['high'] > data['high'].shift(-3))
    )
    data['Swing_Low'] = (
        (data['low'] < data['low'].shift(3)) & 
        (data['low'] < data['low'].shift(-3))
    )

    return data






def identify_fvg(data):
    df = data.copy()
    
    # 1. Look back 2 bars for comparison
    prev_high = df['high'].shift(2)
    prev_low = df['low'].shift(2)
    curr_high = df['high']
    curr_low = df['low']

    # 2. Identify Bullish FVG (Gap between Bar 1 High and Bar 3 Low)
    # Logic: High[i-2] < Low[i]
    bull_mask = prev_high < curr_low
    df['Bullish_FVG_Upper'] = np.where(bull_mask, curr_low, np.nan)
    df['Bullish_FVG_Lower'] = np.where(bull_mask, prev_high, np.nan)

    # 3. Identify Bearish FVG (Gap between Bar 1 Low and Bar 3 High)
    # Logic: Low[i-2] > High[i]
    bear_mask = prev_low > curr_high
    df['Bearish_FVG_Upper'] = np.where(bear_mask, prev_low, np.nan)
    df['Bearish_FVG_Lower'] = np.where(bear_mask, curr_high, np.nan)

    return df
    
    
#def identify_market_structure_shift2(data):
#    """
#    Finds Bullish and Bearish Market Structure Shifts (MSS) across the dataframe.
#    Stops checking a swing point if it is broken OR if the opposing structure is broken (invalidated).
#    """
#    df = data.copy()
#    if hasattr(df.index, 'tz') and df.index.tz is not None:
#        df.index = df.index.tz_localize(None)

#    df = identify_swing_points(df)

#    # Initialise all shift columns as empty / False on every bar
#    df['Bullish_Shift']        = False
#    df['Bearish_Shift']        = False
#    df['CHOCH']                = False
#    df['Broken_Level']         = np.nan
#    df['Protected_Swing_Time'] = pd.NaT
#    df['Shift_Timestamp']      = pd.NaT

#    sh_flag = df['Swing_High'].fillna(False).astype(bool)
#    sl_flag = df['Swing_Low'].fillna(False).astype(bool)

#    swing_highs = df.index[sh_flag].tolist()
#    swing_lows  = df.index[sl_flag].tolist()

#    if not swing_highs and not swing_lows:
#        return df

#    # ── BULLISH MSS ───────────────────────────────────────────────────────────
#    for sh_ts in swing_highs:
#        sh_price = float(df.at[sh_ts, 'high'])
#        
#        # Invalidation level: the most recent Swing Low before this High
#        sl_before = [sl for sl in swing_lows if sl < sh_ts]
#        protect_low = float(df.at[sl_before[-1], 'low']) if sl_before else -float('inf')
#        
#        after = df.loc[sh_ts:].iloc[1:]
#        
#        for row in after.itertuples():
#            if row.high > sh_price:
#                # Bullish Shift identified!
#                idx = row.Index
#                
#                # Protected swing: Find the swing low between the high and the break.
#                between = [sl for sl in swing_lows if sh_ts < sl < idx]
#                if between:
#                    bull_protect_ts = between[-1]
#                else:
#                    gap_df = df.loc[sh_ts:idx].iloc[1:-1]
#                    bull_protect_ts = gap_df['low'].idxmin() if not gap_df.empty else sh_ts

#                df.at[idx, 'Bullish_Shift']        = True
#                df.at[idx, 'Broken_Level']         = sh_price
#                df.at[idx, 'Protected_Swing_Time'] = bull_protect_ts
#                df.at[idx, 'Shift_Timestamp']      = idx
#                break  # Stop checking this swing high, move to the next
#                
#            elif row.low < protect_low:
#                # Bearish shift happened first — this swing high is invalidated/dead.
#                break  # Stop checking this swing high, move to the next

#    # ── BEARISH MSS ───────────────────────────────────────────────────────────
#    for sl_ts in swing_lows:
#        sl_price = float(df.at[sl_ts, 'low'])
#        
#        # Invalidation level: the most recent Swing High before this Low
#        sh_before = [sh for sh in swing_highs if sh < sl_ts]
#        protect_high = float(df.at[sh_before[-1], 'high']) if sh_before else float('inf')
#        
#        after = df.loc[sl_ts:].iloc[1:]
#        
#        for row in after.itertuples():
#            if row.low < sl_price:
#                # Bearish Shift identified!
#                idx = row.Index
#                
#                between = [sh for sh in swing_highs if sl_ts < sh < idx]
#                if between:
#                    bear_protect_ts = between[-1]
#                else:
#                    gap_df = df.loc[sl_ts:idx].iloc[1:-1]
#                    bear_protect_ts = gap_df['high'].idxmax() if not gap_df.empty else sl_ts

#                df.at[idx, 'Bearish_Shift']        = True
#                df.at[idx, 'Broken_Level']         = sl_price
#                df.at[idx, 'Protected_Swing_Time'] = bear_protect_ts
#                df.at[idx, 'Shift_Timestamp']      = idx
#                break  # Stop checking this swing low, move to the next
#                
#            elif row.high > protect_high:
#                # Bullish shift happened first — this swing low is invalidated/dead.
#                break  # Stop checking this swing low, move to the next

#    # ── CHOCH LOGIC ───────────────────────────────────────────────────────────
#    # A Change of Character occurs when the current shift direction opposes the prior shift
#    shift_events = df[df['Bullish_Shift'] | df['Bearish_Shift']].copy()
#    if len(shift_events) >= 2:
#        shift_events['is_bull'] = shift_events['Bullish_Shift']
#        choch_mask = shift_events['is_bull'] != shift_events['is_bull'].shift(1)
#        choch_indices = shift_events[choch_mask].index
#        df.loc[choch_indices, 'CHOCH'] = True

#    return df

def identify_market_structure_shift2(data):
    df = data.copy()
    if hasattr(df.index, 'tz') and df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = identify_swing_points(df)

    # Add columns to track the exact state of the shift
    df['Bullish_Shift']        = False
    df['Bearish_Shift']        = False
    df['Broken_Level']         = np.nan
    df['Protected_Swing_Time'] = pd.NaT
    df['Impulse_End_Price']    = np.nan # NEW: Capture price at the moment of break

    sh_flag = df['Swing_High'].fillna(False).astype(bool)
    sl_flag = df['Swing_Low'].fillna(False).astype(bool)
    swing_highs = df.index[sh_flag].tolist()
    swing_lows  = df.index[sl_flag].tolist()

    # ── BULLISH SCANNER ──────────────────────────────────────────────────
    # Iterate swing highs newest-to-oldest. The first swing high whose break
    # fires on a given bar is the most recent one — which is the correct
    # origin for zone building. Break immediately once found.
    for sh_ts in reversed(swing_highs):
        sh_price = float(df.at[sh_ts, 'high'])
        
        # Reference: The last low BEFORE this high (Invalidation level)
        sl_before = [sl for sl in swing_lows if sl < sh_ts]
        protect_low_val = float(df.at[sl_before[-1], 'low']) if sl_before else -float('inf')
        
        after = df.loc[sh_ts:].iloc[1:]
        for row in after.itertuples():
            # SUCCESS: Price breaks the high
            if row.high > sh_price:
                idx = row.Index
                # Skip if this bar was already tagged by a more-recent swing iteration
                if df.at[idx, 'Bullish_Shift']:
                    break
                # The origin is the swing low that formed BETWEEN the broken swing
                # high and the break candle — the retrace low that preceded the rally.
                # By definition a valid shift requires this low to exist.
                # No between-low = price never retraced = not a clean structure, skip.
                between = [sl for sl in swing_lows if sh_ts < sl < idx]
                if not between:
                    break

                bull_protect_ts = between[-1]  # most recent swing low in the retrace

                df.at[idx, 'Bullish_Shift']        = True
                df.at[idx, 'Broken_Level']         = sh_price
                df.at[idx, 'Protected_Swing_Time'] = bull_protect_ts
                df.at[idx, 'Impulse_End_Price']    = row.high  # fib top = break candle high
                break 
            
            # REVERSAL: Price breaks the low before the high
            elif row.low < protect_low_val:
                break

    # ── BEARISH SCANNER ──────────────────────────────────────────────────
    # Iterate swing lows newest-to-oldest for same reason.
    for sl_ts in reversed(swing_lows):
        sl_price = float(df.at[sl_ts, 'low'])
        sh_before = [sh for sh in swing_highs if sh < sl_ts]
        protect_high_val = float(df.at[sh_before[-1], 'high']) if sh_before else float('inf')
        
        after = df.loc[sl_ts:].iloc[1:]
        for row in after.itertuples():
            if row.low < sl_price:
                idx = row.Index
                # Skip if already tagged by a more-recent swing iteration
                if df.at[idx, 'Bearish_Shift']:
                    break
                # The origin is the swing high that formed BETWEEN the broken swing
                # low and the break candle — the retrace high that preceded the drop.
                # By definition a valid shift requires this high to exist.
                # No between-high = price never retraced = not a clean structure, skip.
                between = [sh for sh in swing_highs if sl_ts < sh < idx]
                if not between:
                    break

                bear_protect_ts = between[-1]  # most recent swing high in the retrace

                df.at[idx, 'Bearish_Shift']        = True
                df.at[idx, 'Broken_Level']         = sl_price
                df.at[idx, 'Protected_Swing_Time'] = bear_protect_ts
                df.at[idx, 'Impulse_End_Price']    = row.low  # fib bottom = break candle low
                break 
            elif row.high > protect_high_val:
                break
    return df









 
# CONFIGURATION CONSTANTS
# ============================================================================

@dataclass
class RegimeThresholds:
    """Thresholds for regime classification"""
    COMPRESSION_ATR_PERCENTILE: float = 0.40
    COMPRESSION_COMP_PERCENTILE: float = 0.30
    EXPANSION_ATR_PERCENTILE: float = 0.65
    TREND_MATURITY_PERCENTILE: float = 0.85


@dataclass
class ModifierConstants:
    """Weight modifiers for different regime states"""
    # Compression regime
    COMPRESSION_FVG_WEIGHT: float = 0.5
    COMPRESSION_DISPLACEMENT_THRESH: float = 0.85
    COMPRESSION_ENTROPY_TOL: float = 1.2

    # Expansion regime
    EXPANSION_FVG_WEIGHT: float = 1.4
    EXPANSION_DISPLACEMENT_THRESH: float = 1.2
    EXPANSION_ENTROPY_TOL: float = 0.8

    # Trend maturity regime
    TREND_COUNTER_PENALTY: float = 2.0
    TREND_FVG_WEIGHT: float = 0.8


@dataclass
class ThresholdScaling:
    """Base scaling factors for dynamic thresholds"""
    BASE_K_MULTIPLIER: float = 1.5
    LOW_VOL_CHOP_FACTOR: float = 0.65
    HIGH_VOL_CHOP_FACTOR: float = 1.0
    BASE_ENTROPY_CAP: float = 0.52
    ENTROPY_CAP_RANGE: float = 0.12
    MIN_PENETRATION_BASE: float = 0.25
    MIN_PENETRATION_RANGE: float = 0.25
    BIAS_LIMIT_BASE: float = 0.10
    BIAS_LIMIT_RANGE: float = 0.10
    TIME_DECAY_MIN: float = 0.02
    TIME_DECAY_RANGE: float = 0.08


@dataclass
class FVGConstants:
    """Constants for Fair Value Gap analysis"""
    BASE_FVG_WEIGHT: float = 1.0
    FVG_WEIGHT_MULTIPLIER: float = 1.5


# ============================================================================
# MAIN FUNCTION
# ============================================================================


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _validate_input_data(df: pd.DataFrame, lookback_window: int) -> Optional[Dict[str, Any]]:
    """Validate input data meets minimum requirements"""
    if df is None or len(df) < lookback_window:
        return {
            "structural_bias": 0.0,
            "entropy": 1.0,
            "bullish": False,
            "bearish": False,
            "regime_info": {
                "state": "INSUFFICIENT_DATA",
                "atr_p": 0.0,
                "trend_p": 0.0,
                "comp_p": 0.0,
                "decay_rate": 0.0,
                "direction": 0.0,
                "dir_thresh": 0.0
            },
            "signal_quality": {
                "balance_entropy": 1.0,
                "structural_entropy": 1.0,
                "fvg_entropy": 1.0,
                "confidence_score": 0.0,
                "bull_components": {},
                "bear_components": {}
            }
        }
    return None


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame has datetime index"""
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        df.index = pd.to_datetime(df.index, utc=True)
    return df


def _validate_required_columns(df: pd.DataFrame) -> None:
    """Validate required columns exist in DataFrame"""
    required_base = ['open', 'high', 'low', 'close']
    missing = [col for col in required_base if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _calculate_or_extract_atr(df: pd.DataFrame, atr_window: int) -> pd.Series:
    """Calculate ATR if not present, otherwise extract from DataFrame"""
    if "ATR" in df.columns:
        return df["ATR"]

    high, low, close = df["high"], df["low"], df["close"]
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_window).mean()


def _calculate_percentile(series: pd.Series, lookback: int, current_value: float) -> float:
    """Calculate percentile rank of current value within lookback window"""
    hist = series.tail(lookback)
    return float((hist < current_value).mean())


def _calculate_dynamic_thresholds(
    atr_percentile: float,
    modifiers: Dict[str, float],
    scale: ThresholdScaling
) -> Dict[str, float]:
    """Calculate all dynamic thresholds based on volatility percentile"""
    disp_thresh = modifiers.get("displacement_thresh", 1.0)
    entropy_tol = modifiers.get("entropy_tol", 1.0)

    base_k = 1.0 + (atr_percentile * scale.BASE_K_MULTIPLIER)
    base_chop = (scale.HIGH_VOL_CHOP_FACTOR if atr_percentile > 0.25
                 else scale.LOW_VOL_CHOP_FACTOR)
    base_entropy_cap = scale.BASE_ENTROPY_CAP + (atr_percentile * scale.ENTROPY_CAP_RANGE)

    return {
        'k_threshold': base_k * disp_thresh,
        'chop_factor': base_chop,
        'dyn_entropy_cap': base_entropy_cap * entropy_tol,
        'dyn_min_penetration': scale.MIN_PENETRATION_BASE + (
            atr_percentile * scale.MIN_PENETRATION_RANGE
        ),
        'dyn_bias_limit': scale.BIAS_LIMIT_BASE + (
            atr_percentile * scale.BIAS_LIMIT_RANGE
        ),
        'dynamic_time_decay': scale.TIME_DECAY_MIN + (
            atr_percentile * scale.TIME_DECAY_RANGE
        )
    }


def _get_bos_structure(
    df: pd.DataFrame,
    side: str,
    swing_lookback: int,
    current_atr: float,
    k_threshold: float
) -> Dict[str, Any]:
    """
    Detect a valid Break of Structure (BOS) and return the displacement leg
    origin and the broken level for use in discount/premium zone calculation.

    Bullish BOS:
        - Price breaks ABOVE a Swing_High (the BOS level)
        - The Swing_Low immediately preceding that swing high is the
          displacement origin (the POI anchor)
        - Displacement = (swing_high_level - preceding_swing_low) / ATR
        - Discount zone = below 50% of that leg, above the swing low

    Bearish BOS:
        - Price breaks BELOW a Swing_Low (the BOS level)
        - The Swing_High immediately preceding that swing low is the
          displacement origin (the POI anchor)
        - Displacement = (preceding_swing_high - swing_low_level) / ATR
        - Premium zone = above 50% of that leg, below the swing high

    Parameters
    ----------
    df : pd.DataFrame
    side : str — 'bull' or 'bear'
    swing_lookback : int — how many recent swing points to scan
    current_atr : float
    k_threshold : float — minimum displacement in ATR multiples to qualify

    Returns
    -------
    Dict with keys:
        bos_level       : float  — the broken swing high/low price
        origin          : float  — the swing low/high that started the leg
        displacement    : float  — leg size in ATR multiples
        midpoint        : float  — 50% equilibrium of the leg
        timestamp       : index  — timestamp of the broken swing
        valid           : bool   — True if a qualifying BOS was found
    """
    empty = {
        'bos_level': None,
        'origin': None,
        'displacement': 0.0,
        'midpoint': None,
        'timestamp': None,
        'valid': False
    }

    eps = 1e-9
    current_atr = max(current_atr, eps)

    if side == 'bull':
        bos_col   = 'Swing_High'   # the level that must be broken
        origin_col = 'Swing_Low'   # the preceding low = discount anchor
        bos_price_col    = 'high'
        origin_price_col = 'low'
    else:
        bos_col   = 'Swing_Low'    # the level that must be broken
        origin_col = 'Swing_High'  # the preceding high = premium anchor
        bos_price_col    = 'low'
        origin_price_col = 'high'

    if bos_col not in df.columns or origin_col not in df.columns:
        return empty

    # Get recent swing highs/lows as candidate BOS levels
    bos_swings = df[df[bos_col] == True].tail(swing_lookback)
    if bos_swings.empty:
        return empty

    current_close = float(df['close'].iloc[-1])

    for bos_idx in bos_swings.index[::-1]:
        bos_price = float(df.at[bos_idx, bos_price_col])

        # Check if current close has broken this level (BOS confirmed)
        if side == 'bull':
            bos_confirmed = current_close > bos_price
        else:
            bos_confirmed = current_close < bos_price

        if not bos_confirmed:
            continue

        # Find the most recent swing on the origin side BEFORE the BOS swing
        bos_pos = df.index.get_loc(bos_idx)
        df_before_bos = df.iloc[:bos_pos]

        origin_swings_before = df_before_bos[df_before_bos[origin_col] == True]
        if origin_swings_before.empty:
            continue

        # The most recent origin swing before the BOS level
        origin_idx = origin_swings_before.index[-1]
        origin_price = float(df.at[origin_idx, origin_price_col])

        # Calculate the displacement of the leg
        leg_size = abs(bos_price - origin_price)
        displacement = leg_size / current_atr

        # Reject weak displacement legs
        if displacement < k_threshold:
            continue

        # Close-body confirmation: at least one candle must have CLOSED
        # beyond the BOS level after the swing (filters wicks/spikes)
        df_after_bos = df.iloc[bos_pos + 1:]
        if df_after_bos.empty:
            continue

        if side == 'bull':
            confirmed_close = (df_after_bos['close'] > bos_price).any()
        else:
            confirmed_close = (df_after_bos['close'] < bos_price).any()

        if not confirmed_close:
            continue

        # Midpoint of the displacement leg = 50% equilibrium
        midpoint = (bos_price + origin_price) / 2.0

        return {
            'bos_level': bos_price,
            'origin': origin_price,
            'displacement': float(displacement),
            'midpoint': float(midpoint),
            'timestamp': bos_idx,
            'valid': True
        }

    return empty


def _calculate_discount_premium_zone(
    structure: Dict[str, Any],
    side: str
) -> Dict[str, Any]:
    """
    Define the valid discount (bull) or premium (bear) entry zone.

    For a bullish setup:
        - The displacement leg runs from origin (swing low) to bos_level (swing high)
        - Discount zone = lower 50% of the leg
        - Price must be: origin < signal_price < midpoint
        - This confirms price has retraced INTO the leg without invalidating structure

    For a bearish setup:
        - The displacement leg runs from origin (swing high) to bos_level (swing low)
        - Premium zone = upper 50% of the leg
        - Price must be: midpoint < signal_price < origin

    Returns
    -------
    Dict with zone_low, zone_high, valid
    """
    if not structure['valid']:
        return {'zone_low': None, 'zone_high': None, 'valid': False}

    origin   = structure['origin']
    midpoint = structure['midpoint']

    if side == 'bull':
        # Discount: price above the swing low (structure intact) and
        # below the midpoint (in the lower half of the leg = discount)
        return {
            'zone_low':  origin,    # structure invalidated if breached
            'zone_high': midpoint,  # must be below this to be in discount
            'valid': True
        }
    else:
        # Premium: price below the swing high (structure intact) and
        # above the midpoint (in the upper half of the leg = premium)
        return {
            'zone_low':  midpoint,  # must be above this to be in premium
            'zone_high': origin,    # structure invalidated if breached
            'valid': True
        }


def _price_in_zone(signal_price: float, zone: Dict[str, Any], side: str) -> bool:
    """
    Check whether signal_price is inside the discount (bull) or premium (bear) zone.

    Bullish discount:  zone_low < signal_price < zone_high
    Bearish premium:   zone_low < signal_price < zone_high
    """
    if not zone['valid']:
        return False
    return zone['zone_low'] < signal_price < zone['zone_high']


def _normalize_displacement(displacement: float, k_threshold: float, cap: float) -> float:
    """Normalize displacement value relative to threshold and cap at maximum."""
    if displacement <= 0:
        return 0.0
    return min(displacement / k_threshold, cap)


def _get_fvg_gradient(
    df: pd.DataFrame,
    signal_price: float,
    side: str,
    fvg_lookback_bars: int
) -> float:
    """Calculate Fair Value Gap gradient at signal price."""
    prefix = 'Bullish' if side == 'bull' else 'Bearish'
    l_col = f"{prefix}_FVG_Lower"
    u_col = f"{prefix}_FVG_Upper"

    if l_col not in df.columns or u_col not in df.columns:
        return 0.0

    active = df.tail(fvg_lookback_bars)

    mask = (
        (active[l_col].notna()) &
        (active[l_col] < signal_price) &
        (active[u_col] > signal_price)
    )

    if not mask.any():
        return 0.0

    r = active[mask].iloc[-1]
    gap = max(r[u_col] - r[l_col], 1e-9)

    if side == "bull":
        return (signal_price - r[l_col]) / gap
    else:
        return (r[u_col] - signal_price) / gap


def _apply_trend_maturity_penalty(
    bull_weight: float,
    bear_weight: float,
    ema_raw_spread: pd.Series,
    counter_trend_penalty: float
) -> Tuple[float, float]:
    """Apply penalty to counter-trend signals in mature trends."""
    if ema_raw_spread.iloc[-1] > 0:
        bear_weight /= counter_trend_penalty
    else:
        bull_weight /= counter_trend_penalty

    return bull_weight, bear_weight


def _apply_direction_penalty(
    weight: float,
    current_direction: float,
    dir_thresh: float,
    side: str
) -> float:
    """
    Apply smooth sigmoid penalty based on EMA/ATR spread and regime threshold.
    Invalidates counter-trend setups organically without hard cutoffs.
    """
    if weight <= 0:
        return 0.0

    k = 10.0

    if side == "bull":
        v = (current_direction + dir_thresh) / max(dir_thresh, 1e-9)
    else:
        v = (dir_thresh - current_direction) / max(dir_thresh, 1e-9)

    multiplier = 1.0 / (1.0 + np.exp(-k * v))
    return weight * multiplier


# ============================================================
# 1. REGIME METRICS
# ============================================================

def _calculate_regime_metrics(
    df: pd.DataFrame,
    atr_series: pd.Series,
    current_atr: float,
    lookback_window: int
) -> Dict[str, Any]:

    eps = 1e-9
    current_atr = max(float(current_atr), eps)

    atr_short = atr_series.tail(20).mean()
    atr_long = atr_series.tail(60).mean()
    atr_slope = (atr_short - atr_long) / current_atr

    ema_fast = df["close"].ewm(span=20, adjust=False).mean()
    ema_slow = df["close"].ewm(span=100, adjust=False).mean()

    ema_raw_spread = ema_fast - ema_slow
    spread_norm_series = ema_raw_spread.abs() / (atr_series + eps)

    direction_series = ema_raw_spread / df["close"]
    current_direction = float(direction_series.iloc[-1])

    current_spread_norm = spread_norm_series.iloc[-1]
    hist_spread = spread_norm_series.tail(lookback_window)

    trend_percentile = float((hist_spread <= current_spread_norm).mean())

    range_series = df["high"].rolling(20).max() - df["low"].rolling(20).min()
    comp_metric_series = range_series / (atr_series + eps)

    current_comp = comp_metric_series.iloc[-1]
    hist_comp = comp_metric_series.tail(lookback_window)

    comp_percentile = float((hist_comp <= current_comp).mean())

    close = df["close"].tail(30)
    net_move = abs(close.iloc[-1] - close.iloc[0])
    total_move = close.diff().abs().sum() + eps
    efficiency = net_move / total_move

    spread_velocity = ema_raw_spread.diff().tail(10).mean() / current_atr

    return {
        "atr_slope": float(atr_slope),
        "trend_percentile": trend_percentile,
        "comp_percentile": comp_percentile,
        "ema_raw_spread": ema_raw_spread,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "efficiency": float(efficiency),
        "spread_velocity": float(spread_velocity),
        "current_direction": current_direction
    }


# ============================================================
# 2. REGIME CLASSIFIER
# ============================================================

def _classify_regime(
    atr_percentile: float,
    comp_percentile: float,
    atr_slope: float,
    trend_percentile: float,
    efficiency: float,
    spread_velocity: float,
    thresholds
) -> str:

    if (
        atr_percentile < thresholds.COMPRESSION_ATR_PERCENTILE
        and comp_percentile < thresholds.COMPRESSION_COMP_PERCENTILE
    ):
        return "COMPRESSION"

    if atr_percentile > thresholds.EXPANSION_ATR_PERCENTILE and efficiency < 0.20:
        return "VOLATILE_CHOP"

    if atr_slope > 0 and efficiency > 0.2 and spread_velocity > 0:
        return "DIRECTIONAL_EXPANSION"

    if atr_percentile > thresholds.EXPANSION_ATR_PERCENTILE and atr_slope > 0:
        return "EXPANSION"

    if trend_percentile > thresholds.TREND_MATURITY_PERCENTILE:
        return "TREND_MATURITY"

    return "NEUTRAL"


# ============================================================
# 3. REGIME MODIFIERS
# ============================================================

def _get_regime_modifiers(regime_state: str) -> Dict[str, float]:

    modifiers = {
        "entropy_tol": 1.0,
        "fvg_weight": 1.0,
        "structure_weight": 1.0,
        "displacement_thresh": 1.0,
        "dir_thresh": 0.35
    }

    if regime_state == "COMPRESSION":
        modifiers["entropy_tol"] = 0.8
        modifiers["displacement_thresh"] = 0.85
        modifiers["dir_thresh"] = 0.50

    elif regime_state == "VOLATILE_CHOP":
        modifiers["entropy_tol"] = 0.7
        modifiers["dir_thresh"] = 0.40

    elif regime_state == "DIRECTIONAL_EXPANSION":
        modifiers["fvg_weight"] = 1.6
        modifiers["structure_weight"] = 1.3
        modifiers["dir_thresh"] = 0.25

    elif regime_state == "EXPANSION":
        modifiers["structure_weight"] = 1.2
        modifiers["displacement_thresh"] = 1.2
        modifiers["dir_thresh"] = 0.30

    elif regime_state == "TREND_MATURITY":
        modifiers["entropy_tol"] = 1.2
        modifiers["structure_weight"] = 1.1
        modifiers["dir_thresh"] = 0.15

    return modifiers


# ============================================================
# 4. ENHANCED ENTROPY ENGINE
# ============================================================

def _calculate_enhanced_entropy(
    bull_weight: float,
    bear_weight: float,
    bull_disp_norm: float,
    bear_disp_norm: float,
    fvg_grad_bull: float,
    fvg_grad_bear: float,
    regime_state: str,
    structural_trend: str = "neutral"
) -> Dict[str, float]:
    """
    Three-component entropy: balance, structural, fvg.
    Weights are redistributed per regime so composite stays on [0, 1].

    Fix A: When structural_trend is confirmed (bullish/bearish), the opposing
           BOS displacement is excluded from structural_entropy. An old bearish
           BOS sitting on a confirmed bullish chart is structurally irrelevant
           and should not inflate entropy. Genuine chop is still caught because
           structural_trend returns 'neutral' and both sides are counted.

    Fix B: When no FVG is present (total_fvg < 0.1), fvg_entropy is 0.0
           instead of 0.5. Absence of an active FVG in a trending move is a
           clean condition, not an uncertain one. The old 0.5 default was
           silently adding 0.16 to every composite entropy reading in trending
           markets with no active FVG.
    """
    eps = 1e-9

    total_weight = bull_weight + bear_weight + eps
    bull_prob = max(bull_weight / total_weight, eps)
    bear_prob = max(bear_weight / total_weight, eps)

    balance_entropy = -(
        bull_prob * np.log2(bull_prob)
        + bear_prob * np.log2(bear_prob)
    )
    balance_entropy /= np.log2(2)

    # FIX A: ignore opposing displacement when trend is confirmed
    if structural_trend == "bullish":
        bull_disp_eff = bull_disp_norm
        bear_disp_eff = 0.0
    elif structural_trend == "bearish":
        bull_disp_eff = 0.0
        bear_disp_eff = bear_disp_norm
    else:
        bull_disp_eff = bull_disp_norm
        bear_disp_eff = bear_disp_norm

    total_disp = bull_disp_eff + bear_disp_eff + eps
    if total_disp < 0.1:
        structural_entropy = 1.0
    else:
        disp_imbalance = abs(bull_disp_eff - bear_disp_eff) / total_disp
        structural_entropy = 1.0 - disp_imbalance

    # FIX B: no active FVG = clean trending condition = 0.0 not 0.5
    total_fvg = abs(fvg_grad_bull) + abs(fvg_grad_bear) + eps
    if total_fvg < 0.1:
        fvg_entropy = 0.0
    else:
        fvg_imbalance = abs(fvg_grad_bull - fvg_grad_bear) / total_fvg
        fvg_entropy = 1.0 - fvg_imbalance

    if regime_state == "COMPRESSION":
        weights = [0.42, 0.36, 0.22]
    elif regime_state in ("EXPANSION", "DIRECTIONAL_EXPANSION"):
        weights = [0.24, 0.41, 0.35]
    elif regime_state == "TREND_MATURITY":
        weights = [0.44, 0.44, 0.12]
    else:
        weights = [0.34, 0.34, 0.32]

    composite_entropy = (
        weights[0] * balance_entropy +
        weights[1] * structural_entropy +
        weights[2] * fvg_entropy
    )

    confidence_score = 1.0 - composite_entropy

    return {
        "balance_entropy": float(balance_entropy),
        "structural_entropy": float(structural_entropy),
        "fvg_entropy": float(fvg_entropy),
        "composite_entropy": float(composite_entropy),
        "confidence_score": float(confidence_score)
    }


# ===========================================================================
# STRUCTURAL TREND
# ===========================================================================

def _get_structural_trend(
    df: pd.DataFrame,
    swing_lookback: int = 50,
    min_swings: int = 2,
    confidence_threshold: float = 0.20,
) -> str:
    """
    Determines the prevailing structural trend direction using pure price action.
    Three swing-only layers — no current close position, no recent drift.

    Layers 4 (close position in range) and 6 (raw close drift) have been
    removed because they respond instantly to a single strong candle and can
    override a genuine downtrend the moment price makes one upward push.
    All weight is now concentrated on swing highs and swing lows only, so the
    trend reading can only change when the actual swing structure changes.

    Weights: L1=0.40 (strict HH/HL or LH/LL), L2=0.30 (majority vote),
             L3=0.20 (regression slope), L5=0.10 (dispersion asymmetry).
    Total = 1.00
    """

    required = ["high", "low", "close", "Swing_High", "Swing_Low"]
    if not all(c in df.columns for c in required):
        return "neutral"

    if len(df) < 10:
        return "neutral"

    sh = df.loc[df["Swing_High"] == True, "high"].tail(swing_lookback).values
    sl = df.loc[df["Swing_Low"]  == True, "low" ].tail(swing_lookback).values

    sh_ok = len(sh) >= min_swings
    sl_ok = len(sl) >= min_swings

    eps = 1e-9
    bull_score = 0.0
    bear_score = 0.0

    if "ATR" in df.columns and not df["ATR"].isna().all():
        price_scale = max(float(df["ATR"].iloc[-1]), eps)
    else:
        price_scale = max(
            float(df["high"].tail(20).max() - df["low"].tail(20).min()) * 0.1,
            eps
        )

    # LAYER 1 — Strict sequential HH+HL / LH+LL (weight: 0.40)
    # Requires the entire swing sequence to be in order.
    # Partial credit (0.5) if only highs or only lows are in sequence.
    if sh_ok and sl_ok:
        layer1_weight = 0.40
        hh = all(sh[i] > sh[i - 1] for i in range(1, len(sh)))
        hl = all(sl[i] > sl[i - 1] for i in range(1, len(sl)))
        lh = all(sh[i] < sh[i - 1] for i in range(1, len(sh)))
        ll = all(sl[i] < sl[i - 1] for i in range(1, len(sl)))

        if hh and hl:
            bull_score += layer1_weight
        elif hh or hl:
            bull_score += layer1_weight * 0.5

        if lh and ll:
            bear_score += layer1_weight
        elif lh or ll:
            bear_score += layer1_weight * 0.5

    # LAYER 2 — Majority vote on consecutive swing pairs (weight: 0.30)
    # Counts how many consecutive swing pairs are ascending vs descending.
    # Robust to one or two outlier swings within a genuine trend.
    layer2_weight = 0.30

    def _majority_dir(arr: np.ndarray) -> float:
        if len(arr) < 2:
            return 0.0
        up = sum(arr[i] > arr[i - 1] for i in range(1, len(arr)))
        dn = sum(arr[i] < arr[i - 1] for i in range(1, len(arr)))
        return (up - dn) / max(len(arr) - 1, 1)

    sh_dir = _majority_dir(sh) if sh_ok else 0.0
    sl_dir = _majority_dir(sl) if sl_ok else 0.0

    sides_used = int(sh_ok) + int(sl_ok)
    if sides_used > 0:
        bull_layer2 = (max(sh_dir, 0) + max(sl_dir, 0)) / sides_used
        bear_layer2 = (max(-sh_dir, 0) + max(-sl_dir, 0)) / sides_used
        bull_score += layer2_weight * bull_layer2
        bear_score += layer2_weight * bear_layer2

    # LAYER 3 — Linear regression slope on swing sequences (weight: 0.20)
    # Fits a straight line through all swing highs and all swing lows.
    # A positive slope on both means the overall sequence is rising.
    layer3_weight = 0.20

    def _norm_slope(arr: np.ndarray) -> float:
        if len(arr) < 2:
            return 0.0
        x = np.arange(len(arr), dtype=float)
        slope = np.polyfit(x, arr, 1)[0]
        return float(np.clip(slope / price_scale, -1.0, 1.0))

    sh_slope = _norm_slope(sh) if sh_ok else None
    sl_slope = _norm_slope(sl) if sl_ok else None

    slopes = [s for s in [sh_slope, sl_slope] if s is not None]
    if slopes:
        composite_slope = float(np.mean(slopes))
        if composite_slope > 0:
            bull_score += layer3_weight * composite_slope
        else:
            bear_score += layer3_weight * abs(composite_slope)

    # LAYER 5 — Swing dispersion asymmetry (weight: 0.10)
    # In a bull trend swing highs spread out more than swing lows (wider range
    # of highs as price explores upward). In a bear trend the opposite.
    if sh_ok and sl_ok:
        layer5_weight = 0.10
        sh_std = float(np.std(sh)) if len(sh) > 1 else 0.0
        sl_std = float(np.std(sl)) if len(sl) > 1 else 0.0
        total_std = sh_std + sl_std
        if total_std > eps:
            ratio = (sh_std - sl_std) / total_std
            if ratio > 0:
                bull_score += layer5_weight * ratio
            else:
                bear_score += layer5_weight * abs(ratio)

    # NOTE: Layer 4 (close position in swing range) and Layer 6 (raw close
    # drift over last 30 bars) have been intentionally removed. Both responded
    # instantly to a single strong candle — price breaking upward on one bar
    # would push close to the top of the range (L4 ~1.0) and create positive
    # drift (L6 positive), together contributing up to 0.35 of total score
    # and overriding a genuine downtrend. The trend reading now only changes
    # when the actual swing high / swing low sequence changes.

    net_score = bull_score - bear_score

    if abs(net_score) < confidence_threshold:
        return "neutral"
    return "bullish" if net_score > 0 else "bearish"


# ===========================================================================
# PATCHED check_valid_liquidity_context
# Only Step 5.5 (new) and the structural_trend modifier block in Step 9 change.
# The function signature, docstring, and all output keys are IDENTICAL.
# ===========================================================================





class WelfordNormalizer:
    """
    Online feature normalization using Welford's algorithm with EMA drift
    correction to prevent the normalizer from going stale over thousands
    of trades.
    """
    def __init__(
        self,
        n_features,
        prior_means=None,
        prior_stds=None,
        prior_weight=10,
        ema_alpha=0.002       # EMA decay for mean — half-life ~350 obs (ln2/0.002)
    ):
        self.n_features = n_features
        self.prior_weight = prior_weight
        self.ema_alpha = ema_alpha

        if prior_means is not None and prior_stds is not None:
            prior_means = np.array(prior_means, dtype=float)
            prior_stds  = np.array(prior_stds,  dtype=float)
            self.n      = prior_weight
            self.mean   = prior_means.copy()
            self.M2     = (prior_stds ** 2) * (prior_weight - 1)
            self._warmed_up = True
        else:
            self.n      = 0
            self.mean   = np.zeros(n_features)
            self.M2     = np.zeros(n_features)
            self._warmed_up = False

        self._min_live_obs = 10
        self._live_obs     = 0

        # EMA mean — separate fast-moving mean for the normalizer
        # Initialised from prior if available, otherwise zeros.
        self._ema_mean = prior_means.copy() if prior_means is not None else np.zeros(n_features)

    @property
    def is_ready(self):
        if self._warmed_up:
            return True
        return self._live_obs >= self._min_live_obs

    def update(self, x):
        self.n          += 1
        self._live_obs  += 1

        # Standard Welford update for variance (M2 / std)
        delta    = x - self.mean
        self.mean += delta / self.n
        delta2   = x - self.mean
        self.M2  += delta * delta2

        # EMA update for mean — decays toward current observation.
        # After 350 observations the influence of the initial mean is ~50%.
        # This prevents the normalizer locking onto a historical mean that
        # no longer reflects current feature distributions.
        self._ema_mean = (1.0 - self.ema_alpha) * self._ema_mean + self.ema_alpha * x

    @property
    def std(self):
        if self.n < 2:
            return np.ones(self.n_features)
        variance = self.M2 / (self.n - 1)
        return np.sqrt(np.maximum(variance, 1e-8))

    def normalize(self, x):
        if not self.is_ready:
            print(f"Normalizer not ready ({self._live_obs} live obs) — returning neutral input.")
            return np.zeros(self.n_features)
        # Use EMA mean for centering (recency-aware) but Welford std for scaling
        # (variance is slower to drift and more robust to single outliers)
        return (x - self._ema_mean) / self.std

    def to_dict(self):
        return {
            "n_features":    self.n_features,
            "prior_weight":  self.prior_weight,
            "ema_alpha":     self.ema_alpha,
            "n":             self.n,
            "mean":          self.mean.tolist(),
            "M2":            self.M2.tolist(),
            "_ema_mean":     self._ema_mean.tolist(),
            "_warmed_up":    self._warmed_up,
            "_live_obs":     self._live_obs,
            "_min_live_obs": self._min_live_obs,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(
            d["n_features"],
            prior_weight=d["prior_weight"],
            ema_alpha=d.get("ema_alpha", 0.002)
        )
        obj.n             = d["n"]
        obj.mean          = np.array(d["mean"])
        obj.M2            = np.array(d["M2"])
        obj._ema_mean     = np.array(d.get("_ema_mean", d["mean"]))  # backward compat
        obj._warmed_up    = d["_warmed_up"]
        obj._live_obs     = d["_live_obs"]
        obj._min_live_obs = d["_min_live_obs"]
        return obj


class DriftDetector:
    """
    Detects regime degradation by comparing short-term win rate against a
    stable long-baseline window. Includes a cooldown period after detection
    to prevent repeated firing before the model has had time to adapt.
    """
    def __init__(
        self,
        short_window=20,
        long_window=100,
        long_baseline_window=300,   # stable reference — much deeper than long_window
        drift_threshold=0.15,
        cooldown_trades=30          # trades to ignore after detecting drift
    ):
        self.short_window         = short_window
        self.long_window          = long_window
        self.long_baseline_window = long_baseline_window
        self.drift_threshold      = drift_threshold
        self.cooldown_trades      = cooldown_trades

        self.results          = deque(maxlen=long_window)
        self.baseline_results = deque(maxlen=long_baseline_window)

        self._cooldown_remaining = 0   # trades until drift can fire again

    def update(self, label):
        self.results.append(label)
        self.baseline_results.append(label)
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

    def detect(self):
        if len(self.results) < self.short_window:
            return False, None, None

        recent    = list(self.results)
        short_wr  = np.mean(recent[-self.short_window:])

        # Use the deep baseline if available, otherwise fall back to long_window
        if len(self.baseline_results) >= self.short_window:
            baseline = list(self.baseline_results)
            long_wr  = np.mean(baseline)
        else:
            long_wr  = np.mean(recent)

        degradation = long_wr - short_wr   # positive = short_wr < long_wr = degrading

        if degradation > self.drift_threshold and self._cooldown_remaining == 0:
            print(
                f"Regime degradation: short_wr={short_wr:.3f}, "
                f"baseline_wr={long_wr:.3f}, drop={degradation:.3f}"
            )
            # Start cooldown — drift cannot fire again for cooldown_trades
            self._cooldown_remaining = self.cooldown_trades
            return True, short_wr, long_wr

        return False, short_wr, long_wr

    def to_dict(self):
        return {
            "short_window":         self.short_window,
            "long_window":          self.long_window,
            "long_baseline_window": self.long_baseline_window,
            "drift_threshold":      self.drift_threshold,
            "cooldown_trades":      self.cooldown_trades,
            "results":              list(self.results),
            "baseline_results":     list(self.baseline_results),
            "_cooldown_remaining":  self._cooldown_remaining,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(
            d["short_window"],
            d["long_window"],
            d.get("long_baseline_window", 300),
            d["drift_threshold"],
            d.get("cooldown_trades", 30)
        )
        obj.results              = deque(d["results"],                           maxlen=d["long_window"])
        obj.baseline_results     = deque(d.get("baseline_results", d["results"]), maxlen=d.get("long_baseline_window", 300))
        obj._cooldown_remaining  = d.get("_cooldown_remaining", 0)
        return obj


class OnlineTradeLearner:
    ENTRY_LEARNER_VERSION = "3.1.0"  # holdout threshold 75%→70%

    def __init__(
        self,
        feature_names,
        lr=0.05,
        l2=0.0001,
        window_size=100,
        lr_cap=1000,            # kept for backward compat, no longer used in _effective_lr
        mae_scale=1.0,
        shadow_mode=False,
        prior_means=None,
        prior_stds=None,
        prior_weight=10,
        weight_clip=10.0,       # max absolute weight value — prevents explosion
    ):
        self.feature_names = feature_names
        self.lr            = lr
        self.l2            = l2
        self.lr_cap        = lr_cap       # retained for save/load compat
        self.mae_scale     = mae_scale
        self.shadow_mode   = shadow_mode
        self.prior_means   = prior_means
        self.prior_stds    = prior_stds
        self.prior_weight  = prior_weight
        self.weight_clip   = weight_clip

        self.weights     = np.zeros(len(feature_names))
        self.bias        = 0.0
        self.trades_seen = 0

        self.recent_results = deque(maxlen=window_size)
        self.normalizer     = WelfordNormalizer(
            len(feature_names),
            prior_means=prior_means,
            prior_stds=prior_stds,
            prior_weight=prior_weight
        )
        self.drift_detector = DriftDetector()
        self.shadow_log     = []

    # ------------------------------------------------------------------
    # Core internals
    # ------------------------------------------------------------------

    def _sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    def _get_feature_array(self, feature_dict):
        missing = [f for f in self.feature_names if f not in feature_dict]
        if missing:
            print(f"Missing features defaulting to 0.0: {missing}")
        return np.array([feature_dict.get(f, 0.0) for f in self.feature_names])

    def _effective_lr(self):
        # LR decays naturally with sqrt(trades_seen) — no artificial cap.
        # The floor (lr * 0.01) is the actual lower bound, preventing the
        # model from fully stopping adaptation at any trade count.
        # At lr=0.05: floor = 0.0005, reached around trade ~10000.
        base     = self.lr / np.sqrt(max(self.trades_seen, 1))
        lr_floor = self.lr * 0.01
        return max(base, lr_floor)

    def _normalize_mae(self, mae):
        mae_pct = mae * 100.0
        scaled  = mae_pct / max(self.mae_scale, 1e-8)
        return 1.0 / (1.0 + scaled)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_proba(self, feature_dict):
        x      = self._get_feature_array(feature_dict)
        x_norm = self.normalizer.normalize(x)
        score  = np.dot(self.weights, x_norm) + self.bias
        return self._sigmoid(score)

    def get_dynamic_threshold(self, min_trades=20, edge_required=0.05, default_threshold=0.55):
        if len(self.recent_results) < min_trades:
            return default_threshold
        rolling_win_rate = np.mean(self.recent_results)
        shift            = np.clip(edge_required, 0.03, 0.10)
        return np.clip(rolling_win_rate + shift, 0.10, 0.85)

    def allow_trade(self, feature_dict, edge_required=0.05):
        p         = self.predict_proba(feature_dict)
        threshold = self.get_dynamic_threshold(edge_required=edge_required)
        decision  = p >= threshold

        if self.shadow_mode:
            self.shadow_log.append({
                "proba":       round(p, 4),
                "threshold":   round(threshold, 4),
                "would_allow": decision
            })
            return True, p, threshold

        return decision, p, threshold

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(self, feature_dict, trade_profit, mae, time_held_minutes=0.0, min_profit=0.001):
        x = self._get_feature_array(feature_dict)

        self.normalizer.update(x)
        x_norm = self.normalizer.normalize(x)

        label = 1 if trade_profit > min_profit else 0
        self.recent_results.append(label)
        self.drift_detector.update(label)

        drifted, short_wr, long_wr = self.drift_detector.detect()
        if drifted:
            # Reset LR schedule — makes model more receptive to new data.
            self.trades_seen = max(self.trades_seen // 2, 1)
            # Decay weights so stale feature relationships from the old regime
            # don't dominate the new one. 0.7 partially forgets without wiping.
            self.weights *= 0.7

        score = np.dot(self.weights, x_norm) + self.bias
        pred  = self._sigmoid(score)
        error = label - pred

        # Sample weight: magnitude × risk quality × time decay
        magnitude_weight = min(abs(trade_profit) + 1.0, 5.0)
        risk_penalty     = self._normalize_mae(mae)
        # Time decay: trades resolved quickly carry more weight.
        # 30-minute half-life. Floor at 0.2 so long trades still contribute.
        time_decay       = max(1.0 / (1.0 + time_held_minutes / 30.0), 0.2)
        sample_weight    = magnitude_weight * risk_penalty * time_decay

        self.trades_seen += 1
        lr             = self._effective_lr()
        adjusted_error = error * sample_weight

        self.weights += lr * (adjusted_error * x_norm - self.l2 * self.weights)
        self.bias    += lr * adjusted_error

        # Hard clip weights to prevent explosion.
        # L2 alone (0.0001) is too weak to bound weights over thousands of trades.
        # Without clipping, steady-state weight magnitude = error/L2 ≈ 3000.
        # Clip to [-weight_clip, +weight_clip] — large enough to express strong
        # learned preferences, small enough to prevent gradient chaos.
        self.weights = np.clip(self.weights, -self.weight_clip, self.weight_clip)

    # ------------------------------------------------------------------
    # Feature Importance
    # ------------------------------------------------------------------

    def feature_importance(self, top_n=None):
        importance = sorted(
            zip(self.feature_names, np.abs(self.weights), self.weights),
            key=lambda x: x[1],
            reverse=True
        )
        if top_n is not None:
            importance = importance[:top_n]
        report = []
        for name, abs_w, raw_w in importance:
            direction = "bullish" if raw_w > 0 else "bearish"
            report.append({
                "feature":    name,
                "importance": round(abs_w, 6),
                "direction":  direction,
                "raw_weight": round(raw_w, 6)
            })
        return report

    def log_feature_importance(self, top_n=10):
        print(f"--- Top {top_n} Feature Importances ---")
        for entry in self.feature_importance(top_n=top_n):
            print(
                f"  {entry['feature']:<30} importance={entry['importance']:.6f}  "
                f"direction={entry['direction']}  raw={entry['raw_weight']:.6f}"
            )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def diagnostics(self):
        win_rate  = float(np.mean(self.recent_results)) if self.recent_results else None
        threshold = self.get_dynamic_threshold()
        _, short_wr, long_wr = self.drift_detector.detect()

        return {
            "trades_seen":        self.trades_seen,
            "normalizer_ready":   self.normalizer.is_ready,
            "normalizer_live_obs":self.normalizer._live_obs,
            "win_rate":           win_rate,
            "threshold":          threshold,
            "short_wr":           short_wr,
            "long_wr":            long_wr,
            "effective_lr":       self._effective_lr(),
            "feature_means":      self.normalizer.mean.tolist(),
            "feature_stds":       self.normalizer.std.tolist(),
            "ema_means":          self.normalizer._ema_mean.tolist(),
            "weight_max_abs":     float(np.max(np.abs(self.weights))),
            "drift_cooldown":     self.drift_detector._cooldown_remaining,
            "weights":            dict(zip(self.feature_names, self.weights.tolist())),
            "bias":               self.bias,
            "top_features":       self.feature_importance(top_n=5)
        }

    def shadow_summary(self):
        if not self.shadow_log:
            return {"message": "No shadow log data."}
        total      = len(self.shadow_log)
        would_allow = sum(1 for e in self.shadow_log if e["would_allow"])
        return {
            "total_evaluated": total,
            "would_allow":     would_allow,
            "would_filter":    total - would_allow,
            "filter_rate":     round((total - would_allow) / total, 4)
        }

    # ------------------------------------------------------------------
    # Persistence — backward compatible with old save format
    # ------------------------------------------------------------------

    def save(self, path):
        state = {
            "feature_names":  self.feature_names,
            "lr":             self.lr,
            "l2":             self.l2,
            "lr_cap":         self.lr_cap,
            "mae_scale":      self.mae_scale,
            "shadow_mode":    self.shadow_mode,
            "prior_means":    self.prior_means,
            "prior_stds":     self.prior_stds,
            "prior_weight":   self.prior_weight,
            "weight_clip":    self.weight_clip,
            "weights":        self.weights.tolist(),
            "bias":           self.bias,
            "trades_seen":    self.trades_seen,
            "recent_results": list(self.recent_results),
            "window_size":    self.recent_results.maxlen,
            "normalizer":     self.normalizer.to_dict(),
            "drift_detector": self.drift_detector.to_dict()
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            state = json.load(f)

        obj = cls(
            feature_names=state["feature_names"],
            lr=state["lr"],
            l2=state["l2"],
            lr_cap=state["lr_cap"],
            mae_scale=state["mae_scale"],
            shadow_mode=state["shadow_mode"],
            prior_means=state.get("prior_means"),
            prior_stds=state.get("prior_stds"),
            prior_weight=state.get("prior_weight", 10),
            window_size=state["window_size"],
            weight_clip=state.get("weight_clip", 10.0),   # backward compat default
        )
        obj.weights        = np.array(state["weights"])
        obj.bias           = state["bias"]
        obj.trades_seen    = state["trades_seen"]
        obj.recent_results = deque(state["recent_results"], maxlen=state["window_size"])
        obj.normalizer     = WelfordNormalizer.from_dict(state["normalizer"])
        obj.drift_detector = DriftDetector.from_dict(state["drift_detector"])

        print(f"Model loaded from {path}")
        return obj



class ExitOnlineLearner(OnlineTradeLearner):
    """
    Online learner specialized for EXIT timing decisions.
    Inherits all of OnlineTradeLearner's infrastructure (Welford normalizer,
    DriftDetector, save/load, feature importance) but is trained on in-trade
    state features rather than pre-entry context features.

    Core capability: Instead of a fixed ATR multiplier, this learner outputs
    a dynamic multiplier — wide when the move is young (high hold confidence),
    tight when the move is exhausting (low hold confidence).
    """

    # Bump to force a full retrain of all saved exit learners.
    # Format mirrors ASA_VERSION: MAJOR.MINOR.PATCH
    EXIT_LEARNER_VERSION = "3.4.0"  # holdout threshold 75%→70%

    EXIT_THRESHOLD   = 0.35   # hold_proba must fall below this to trigger an ML exit
    MIN_EXIT_TRADES  = 10     # minimum CLOSED trades before exit learner is allowed to act
                              # (bars are not trades — a single volatile trade can produce
                              #  20+ bar snapshots and saturate recent_results in one go)

    EXIT_FEATURE_NAMES = [
        "unrealized_pnl_pct",    # Current P&L as % of entry price
        "mfe_pct",               # Max favorable excursion so far (%)
        "mae_pct",               # Max adverse excursion so far (%)
        "pnl_retracement_ratio", # How much of the MFE peak has been given back (0=none,1=all)
        "bars_held_norm",        # bars_held / max_expected_bars capped at 1.0
        "atr_expansion_ratio",   # current_atr / atr_at_entry — >1 means ATR expanding
        "atr_percentile",        # Where current ATR sits in historical distribution
        "normalized_range",      # Current bar range / ATR (spike detection)
        "rsi_dev",               # RSI deviation from its rolling mean
        "adx",                   # Trend strength
        "ema_slope_norm",        # EMA20 slope normalised by ATR
        "is_reversal_pin",       # Pin bar AGAINST trade direction (exhaustion signal)
        "is_reversal_engulf",    # Engulfing AGAINST trade direction
        "direction",             # 1 = bullish trade, 0 = bearish trade
    ]

    def __init__(self, **kwargs):
        kwargs.setdefault("feature_names", self.EXIT_FEATURE_NAMES)
        kwargs.setdefault("lr", 0.05)
        kwargs.setdefault("l2", 0.0001)
        kwargs.setdefault("window_size", 150)   # more trades needed for exit patterns
        kwargs.setdefault("weight_clip", 10.0)
        super().__init__(**kwargs)
        self.completed_trades = 0  # counts CLOSED trades, not bar snapshots

    # ------------------------------------------------------------------
    # Exit-specific decisions
    # ------------------------------------------------------------------

    def get_atr_multiplier(
        self,
        exit_features: dict,
        base_factor: float = 1.5,
        tight_factor: float = 0.7,
        wide_factor: float = 3.0,
    ) -> float:
        """
        Returns the ATR trail multiplier to use for the current bar.

        Logic:
          - High hold_proba (model confident move continues) → WIDE trail
            so we don't get stopped out of a young move.
          - Low hold_proba (move looks exhausted) → TIGHT trail
            so we lock in profits before the reversal.

        Before the model is warm, returns base_factor unchanged.
        """
        if not self.normalizer.is_ready:
            return base_factor

        hold_proba = self.predict_proba(exit_features)
        # Linear blend: hold_proba=1.0 → wide_factor, hold_proba=0.0 → tight_factor
        return tight_factor + hold_proba * (wide_factor - tight_factor)

    def should_exit_now(
        self,
        exit_features: dict,
        exit_threshold: float = 0.35,
    ) -> bool:
        """
        Returns True when the model's confidence in HOLDING drops below
        exit_threshold — i.e., it believes the move is done and we should
        close immediately regardless of the trailing stop level.

        Before the model is warm this always returns False (no premature exits).
        """
        if not self.normalizer.is_ready:
            return False
        hold_proba = self.predict_proba(exit_features)
        return hold_proba < exit_threshold

    # ------------------------------------------------------------------
    # Retrospective labelling helper
    # ------------------------------------------------------------------

    @staticmethod
    def compute_hold_label(
        pnl_at_bar: float,
        peak_mfe: float,
        continuation_threshold: float = 0.30,
    ) -> int:
        """
        Was it correct to HOLD at this bar?

        Label = 1 (HOLD was right) if the remaining profit after this bar
        was at least continuation_threshold × pnl_at_bar.
        Label = 0 (EXIT was right) otherwise.

        Args:
            pnl_at_bar:             Unrealised P&L (%) at the snapshot bar.
            peak_mfe:               Best MFE (%) achieved before the trade closed.
            continuation_threshold: Fraction of current P&L that must remain.
        """
        remaining = peak_mfe - pnl_at_bar
        return 1 if remaining > pnl_at_bar * continuation_threshold else 0



# ============================================================================
# AUTONOMOUS STRATEGY AGENT
# ============================================================================
# Discovers profitable setups beyond the rule-based vocabulary by learning
# statistical fingerprints directly from historical bar data.
#
# Design rules (no redundancy):
#   - Reuses compute_indicators / identify_swing_points / identify_fvg
#     columns — never recalculates what is already on the df.
#   - Reuses _calculate_percentile() for ATR rank.
#   - Reuses WelfordNormalizer / DriftDetector from OnlineTradeLearner.
#   - Uses is_pin_bar / is_engulfing from SniperMomentumChecker via the
#     checker reference passed at construction.
#   - Labelling scans forward bar-by-bar (not fixed window) so the move
#     duration is data-driven, not hardcoded.
# ============================================================================

class AutonomousStrategyAgent:
    """
    Discovers entry setups by learning feature combinations that preceded
    clean directional moves in the last 1000 bars of history.

    Columns it reads (all produced before ASA is called):
        From compute_indicators(): ATR, +DI, -DI, ADX, ema20, ema50, ema200,
            RSI_14, EMA_Slope, tickVolume, open, high, low, close
        From identify_swing_points(): Swing_High, Swing_Low
        From identify_fvg(): Bullish_FVG_Lower/Upper, Bearish_FVG_Lower/Upper

    Nothing else. No external API calls. No re-computation of indicators.
    """

    # ── feature manifest ──────────────────────────────────────────────────────
    # 22 features total. Every name maps to something derivable from the
    # columns listed above on df_1m or df_5m.
    #
    # ⚠️ WARNING: The last three features MUST always be hmm_prob_choppy,
    # hmm_prob_volatile, hmm_prob_trending (in that order). The _get_hmm_feature_indices()
    # method depends on this ordering. If you append new features, add them BEFORE
    # these three HMM features, or update the method to dynamically locate them.
    FEATURE_NAMES = [
            # ── 5m: trend & momentum ─────────────────────────────────────────
            # 5m_adx      : HTF trend strength (no direction — direction via di_spread)
            # 5m_di_spread: (+DI - -DI)/100 — single directional DI signal;
            #               replaces 5m_plus_di + 5m_minus_di (both redundant given spread)
            # 5m_price_slope_fast: linear-regression slope of close — cleaner trend signal
            # 5m_momentum_3: short-burst momentum; 5m_momentum_8 dropped (redundant)
            # 5m_price_roc dropped (same information as slope + momentum_3)
            "5m_adx",
            "5m_di_spread",
            "5m_rsi",
            "5m_price_slope_fast",
            "5m_momentum_3",
            # ── 5m: volatility regime ────────────────────────────────────────
            # 5m_atr_percentile REPLACED by ctx_efficiency:
            #   efficiency = net_move / total_move over 30 bars — the purest
            #   chop detector available. A choppy market covers distance without
            #   going anywhere (low efficiency); a trending one moves directionally
            #   (high efficiency). ATR percentile only measures volatility magnitude,
            #   not directionality — efficiency captures what actually matters for
            #   deciding whether to trade.
            "ctx_efficiency",
            "5m_atr_expansion",
            # ── 5m: structure & value ────────────────────────────────────────
            # close_vs_range_mid REPLACED by ctx_structural_bias:
            #   structural_bias = (bull_weight - bear_weight) / total_strength,
            #   clipped [-1, 1]. Encodes BOS displacement strength, FVG gradient,
            #   regime weighting, and directional sigmoid — all in one scalar.
            #   close_vs_range_mid was a pure price-position feature; structural_bias
            #   is a higher-order composite that directly answers "does this market
            #   have a clean directional edge right now?"
            "ctx_structural_bias",
            "5m_close_position_in_range",
            "5m_body_ratio",
            "5m_in_bull_fvg",
            "5m_in_bear_fvg",
            "5m_swing_hi_dist",
            "5m_swing_lo_dist",
            # ── 5m: new context features ─────────────────────────────────────
            # 5m_bb_position      : Bollinger Band position on 5m (20-bar, 2σ).
            #                       (close - lower) / (upper - lower), clipped to [-0.5, 1.5].
            #                       Volatility-adaptive — captures band compression / expansion
            #                       and mean-reversion pressure that rolling range-mid misses.
            # ctx_entropy         : REPLACES 5m_slope_r2.
            #                       Composite entropy from check_valid_liquidity_context:
            #                       three-component weighted sum of balance_entropy (bull/bear
            #                       weight imbalance), structural_entropy (BOS displacement
            #                       imbalance), and fvg_entropy (FVG gradient imbalance).
            #                       Range [0, 1] — low = clean directional setup,
            #                       high = choppy / ambiguous. slope_r2 only measured
            #                       linearity of price; ctx_entropy measures structural
            #                       directional clarity across three independent dimensions.
            # 5m_price_rsi_agreement : sign of (price_slope_fast × (RSI − 50)).
            #                       +1 = price direction and RSI momentum aligned.
            #                       −1 = divergence (leading reversal signal).
            #                       Explicit interaction — GaussianNB cannot learn this itself.
            "5m_bb_position",
            "ctx_entropy",
            "5m_price_rsi_agreement",
            # ── 1m: entry-bar signals ────────────────────────────────────────
            # 1m_adx dropped (redundant with 5m_adx for HTF context)
            # 1m_rsi dropped (redundant with 5m_rsi; rsi_dev already captures deviation)
            # 1m_momentum_8 dropped (redundant with momentum_3 + slope)
            # 1m_upper_wick / 1m_lower_wick dropped (captured by body_ratio + close_position)
            # 1m_tick_volume_ratio dropped — tickVolume not available in this dataset
            "1m_rsi_dev",
            "1m_di_spread",
            "1m_price_slope_fast",
            "1m_momentum_3",
            "1m_atr_percentile",
            "1m_atr_expansion",
            "1m_close_vs_range_mid",
            "1m_close_position_in_range",
            "1m_body_ratio",
            "1m_normalized_range",
            # ── 1m: new entry-bar features ───────────────────────────────────
            # 1m_bb_position : Bollinger Band position on 1m (20-bar, 2σ).
            #                  Same formula as 5m_bb_position. When 5m is compressed
            #                  and 1m breaks out, the cross-TF divergence is a breakout signal.
            # 1m_candle_run  : consecutive same-direction closes, signed and capped at ±5.
            #                  Positive = bullish streak (continuation pressure).
            #                  Negative = bearish streak. Zero = reversal / doji.
            #                  Captures sequential momentum context that momentum_3 misses.
            # 1m_slope_r2    : R² of the 10-bar regression on 1m. Filters noisy entry bars —
            #                  a structured directional move scores high; random displacement
            #                  scores low. Companion to 1m_price_slope_fast.
            "1m_bb_position",
            "1m_candle_run",
            "1m_slope_r2",
            # ── cross-tf ─────────────────────────────────────────────────────
            # tf_momentum_agreement / tf_di_agreement dropped — binary flags that
            # add no info GaussianNB can't already see from the raw features above
            # tf_volatility_squeeze dropped — same ratio as tf_atr_ratio
            "tf_rsi_spread",
            "tf_atr_ratio",
            # ── time encoding ────────────────────────────────────────────────
            "sin_time",
            "cos_time",
            # ── HMM regime posteriors ─────────────────────────────────────────
            # Three floats (sum to 1.0) — the HMM posterior probability of each
            # hidden state for this bar. Feeding all three lets GaussianNB learn
            # not just which regime is dominant but how confident that assignment
            # is. A bar with [0.95, 0.03, 0.02] is very different from one with
            # [0.45, 0.35, 0.20] even if both decode to state 0.
            # All three default to 0.333 (uniform / maximum uncertainty) before
            # the HMM is trained so no false regime bias is introduced at startup.
            "hmm_prob_choppy",
            "hmm_prob_volatile",
            "hmm_prob_trending",
    ]

    # ⚠️ CRITICAL: HMM posterior feature indices - dynamically computed from FEATURE_NAMES
    # These MUST be used instead of hardcoded [-3:] slices to prevent silent corruption
    # if FEATURE_NAMES order ever changes.
    @classmethod
    def _get_hmm_feature_indices(cls):
        """Return the indices of HMM posterior features in FEATURE_NAMES."""
        return [
            cls.FEATURE_NAMES.index("hmm_prob_choppy"),
            cls.FEATURE_NAMES.index("hmm_prob_volatile"),
            cls.FEATURE_NAMES.index("hmm_prob_trending"),
        ]

    _CLASSES = np.array([-1, 1])   # bear setup / bull setup — 0 filtered before training

    # ── VERSION ───────────────────────────────────────────────────────────────
    # Bump this string on every upload that should trigger a full retrain.
    # _load_asa() compares this against the value stored in MongoDB.
    # Mismatch → model_ready = False → normal retrain path fires on next candle.
    # Format: MAJOR.MINOR.PATCH
    #   MAJOR — architecture change (new features, new ensemble logic)
    #   MINOR — label/training param change
    #   PATCH — bug fix that affects model behaviour
    # Do NOT bump for comment edits, logging changes, or non-ML code changes.
    ASA_VERSION = "6.7.0"  # holdout threshold 75%→70% for all four models

    TRAIN_STRIDE = 5   # bars between training candidates — halved for denser training data, more labeled setups

    # ── REWARD REGRESSOR ──────────────────────────────────────────────────────
    # ── QUALITY CLASSIFIER ───────────────────────────────────────────────────
    # Trained alongside ExtraTrees direction classifier. Bins each directional
    # bar into quality tiers based on reward = MFE/ATR - (ALPHA × MAE/ATR).
    # Separate bull/bear classifiers — same feature set, direction-specific labels.
    # Only fires when classifier approves direction AND quality tier = HIGH.
    #
    # QUALITY_ALPHA:        drawdown penalty weight in reward formula
    # QUALITY_HIGH_PCT:     top X% of reward scores = HIGH tier (label 1)
    # QUALITY_LOW_PCT:      bottom X% = LOW tier (label 0); middle = dropped
    # QUALITY_MIN_ACCURACY: holdout accuracy floor before classifier gets blocking rights
    # QUALITY_MIN_SHADOW:   closed trades needed in shadow before blocking live signals
    QUALITY_ALPHA        : float = 1.5   # MAE penalty — drawdown hurts 1.5× more than MFE helps
    QUALITY_HIGH_PCT     : int   = 40    # top 40% of reward scores = HIGH quality (label 1) — aggressive: more setups qualify
    QUALITY_LOW_PCT      : int   = 33    # bottom 33% = LOW quality (label 0); middle discarded
    QUALITY_MIN_ACCURACY : float = 0.75  # holdout accuracy gate — must beat 75% (vs 50% random); aggressive gate requiring genuine edge
    QUALITY_MIN_SHADOW   : int   = 10    # closed trades needed before quality gate blocks signals — faster activation

    # ── PER-SYMBOL LABEL PARAM BOUNDS ─────────────────────────────────────────
    # Auto-tuner in _batch_train searches within these bounds to find params
    # that yield enough bull AND bear labels for the specific instrument.
    # (mfe_min, mfe_max, mae_min, mae_max, bars_min, bars_max)
    SYMBOL_LABEL_BOUNDS: dict = {
        # (mfe_min, mfe_max, mae_min, mae_max, bars_min, bars_max)
        # CONSTRAINT: mae_max <= mfe_min / 2.5 — enforces MFE >= 2.5× MAE
        # across the entire search space so no grid combo can slip through.
        # mae_max tightened from 0.60 → 0.40 — model only labels clean moves
        # with minimal adverse excursion before the target is reached.
        "Volatility 10 Index":      (1.5, 4.0, 0.2, 0.40, 10, 90),
        "Volatility 50 Index":      (1.5, 4.0, 0.2, 0.40, 10, 90),
        "Volatility 75 Index":      (1.5, 4.0, 0.2, 0.40, 10, 90),
        "Volatility 75 (1s) Index": (1.5, 4.0, 0.2, 0.40, 10, 90),
    }
    # Fallback bounds for any symbol not listed above
    DEFAULT_LABEL_BOUNDS: tuple = (1.5, 4.0, 0.2, 0.40, 10, 90)

    # ── LABEL PARAMETERS — single source of truth ─────────────────────────────
    # Change these values here to retune the ASA label quality.
    # On next bot restart, _load_asa() compares these against what was saved
    # in the DB. If they differ, force_retrain is set automatically — no
    # manual flag script needed. Just change the values and restart the bot.
    LABEL_MIN_MFE  : float = 1.5   # ATR units price must move in trade direction
    LABEL_MAX_MAE  : float = 0.4   # ATR units allowed against — tightened from 0.6 for cleaner setup labels
    LABEL_MAX_BARS : int   = 10    # bars (minutes) allowed to reach the target

    # Stop sizing: percentile of historical MAE distribution used to set the SL.
    # 85 means only 15% of historical valid setups had an adverse move large
    # enough to hit this stop before reaching target.
    # Raise to tighten stops (more SL hits, smaller losses).
    # Lower to widen stops (fewer SL hits, larger losses when wrong).
    SL_MAE_PERCENTILE: int = 90   # raised from 85 — only 10% of valid setups had adverse move this large; gives trades more breathing room

    # ── FEATURE CONSISTENCY AUDIT ─────────────────────────────────────────────
    # Minimum fraction of the 11 directional features that must agree with the
    # signal direction before entry is allowed.
    # 0.66 = at least 7 of 11 features must point the same way as the signal.
    # Raise to tighten (fewer but cleaner signals).
    # Lower to relax (more signals but noisier narrative).
    # The 11 features audited are the only features that are explicitly signed
    # with respect to direction — all other features are regime/volatility
    # context that the models have already priced in via their training.
    CONSISTENCY_MIN_RATIO: float = 0.66

    # ── HOLDOUT ACCURACY GATE — single source of truth ───────────────────────
    # The Guardian (GaussianNB) must achieve at least this directional accuracy
    # on real setups (label = 1 or -1) in the holdout set before being allowed
    # to trade. Applied consistently in:
    #   • _batch_train_inner  — cold-start and daily Guardian retrain
    #   • _revalidate         — live periodic drift check
    #   • Guardian fallback   — when Student degrades, Guardian must still clear this
    #
    # 0.70 = model must call direction correctly on 70%+ of real setups.
    # Lowered from 0.70 — synthetic Volatility indices produce noisier patterns
    # than FX/equities, making 70% structurally difficult to reach consistently.
    # 0.65 is still 15pp above the 0.50 random coin-flip baseline and is a
    # meaningful quality gate. Raise back to 0.70 if paper results show too
    # many bad entries.
    HOLDOUT_MIN_ACCURACY: float = 0.70

    # ── HMM REGIME MODEL ──────────────────────────────────────────────────────
    # Trained first in _batch_train_inner on the full 5000-bar history.
    # Decodes every bar into posterior probabilities over N hidden states.
    # Those probabilities are appended to the Guardian feature vector so
    # GaussianNB learns regime-conditional patterns — the same RSI+ADX setup
    # carries different signal value in a trending vs choppy regime.
    #
    # HMM_N_REGIMES  : 3 states — choppy (low ADX+NATR), volatile (high NATR),
    #                  trending (high ADX). Sorted by 2D composite after fitting
    #                  so labels are correct and stable across retrains.
    # HMM_FEATURES   : observation columns — Vol_Bucket excluded (discrete
    #                  integers violate GaussianHMM continuous emission assumption).
    HMM_N_REGIMES : int  = 3
    HMM_FEATURES  : list = ["NATR", "ADX", "EMA_Slope"]
    # Vol_Bucket removed — it is a discrete integer (0-4 qcut bucket) which
    # violates the GaussianHMM continuous emission assumption and corrupts the
    # EM variance estimates. NATR already captures volatility continuously and
    # is StandardScaler-normalised before fit, making Vol_Bucket redundant.

    # ── HMM HEALTH MONITORING ─────────────────────────────────────────────────
    # After every ExtraTrees retrain, the average feature importance of the three
    # HMM posterior features is checked. If it falls below HMM_IMPORTANCE_THRESHOLD
    # the HMM is considered stale — a forced retrain is triggered immediately.
    # If importance is still low after the forced retrain, posteriors are neutralised
    # to uniform [1/3, 1/3, 1/3] so degraded regime signals cannot mislead the
    # Guardian and ExtraTrees. A notification is sent in both cases.
    HMM_IMPORTANCE_THRESHOLD : float = 0.02   # combined avg importance below this = stale

    def __init__(self, symbol: str, checker):
        """
        Parameters
        ----------
        symbol  : trading symbol string (for logging)
        checker : SniperMomentumChecker instance — used to call
                  is_pin_bar / is_engulfing without duplicating them.
        """
        self.symbol  = symbol
        self.checker = checker          # reference, no copy

        self.normalizer = WelfordNormalizer(len(self.FEATURE_NAMES))

        self.clf = SGDClassifier(
            loss="log_loss",            # gives predict_proba
            penalty="l2",
            alpha=0.005,
            max_iter=1,
            warm_start=True,
            random_state=42,
        )
        self._clf_sample_weights = {-1: 1.0, 1: 1.0}  # used only in batch warmup partial_fit — not in live updates
        self._pac_sample_weights = {-1: 1.0, 1: 1.0}  # used only in batch warmup partial_fit — not in live updates

        # Student 2 — modified_huber SGD (PAC equivalent).
        # modified_huber loss: more aggressive error correction than log_loss,
        # faster convergence on small datasets, AND supports predict_proba.
        # Live partial_fit calls use no sample_weight — PAC adapts naturally to
        # the live directional distribution. _label_bar already guarantees every
        # training example meets the high MFE / low MAE quality standard.
        # PAC-equivalent using SGDClassifier (PA-I update rule).
        # PassiveAggressiveClassifier is deprecated in sklearn 1.8+.
        # loss='modified_huber' — smoothed hinge that supports predict_proba().
        # loss='hinge' does NOT support predict_proba() — _get_proba() would
        # silently return (0.5, 0.5) on every call, permanently breaking Phase
        # 2 and Phase 3 ensemble decisions. modified_huber gives near-identical
        # PA-I convergence behaviour while enabling calibrated probabilities.
        self.pac = SGDClassifier(
            loss='modified_huber',
            penalty=None,
            learning_rate='optimal',  # 'pa1' only works with 'hinge' — incompatible
                                      # with 'modified_huber'. 'optimal' uses an
                                      # adaptive schedule that converges well for
                                      # online learning on financial time series.
            max_iter=1,
            warm_start=True,
            random_state=42,
        )
        self._pac_ready = False         # True after first partial_fit

        # ── STUDENT PREDICTION ACCURACY GATE ─────────────────────────────────
        # Before PAC/SGD get Phase 2/3 rights they must prove directional accuracy
        # on live bars using the same MFE/MAE labelling standard as the Guardian.
        # Before each partial_fit we ask each model to predict, then compare to
        # the actual label. Accuracy is measured over a rolling window.
        #
        # Gate requires BOTH:
        #   1. Minimum samples (STUDENT_MIN_PRED_SAMPLES) — avoids noise on tiny windows
        #   2. Rolling accuracy >= STUDENT_MIN_PRED_ACCURACY (75%) — same bar as Guardian
        #
        # Until the gate passes, the model falls back to the previous phase.
        self._pac_pred_log: deque = deque(maxlen=100)  # True/False per directional bar
        self._sgd_pred_log: deque = deque(maxlen=100)  # True/False per directional bar
        self.STUDENT_MIN_PRED_ACCURACY: float = 0.75   # must match Guardian holdout gate
        self.STUDENT_MIN_PRED_SAMPLES:  int   = 50     # minimum predictions before gate activates

        self.model_ready = False

        # Rolling memory of historical MAE (in ATR units) for each direction.
        # maxlen=500 so live observations gradually displace training-era entries,
        # keeping stop sizing calibrated to current market conditions.
        self._mae_bull: deque = deque(maxlen=500)
        self._mae_bear: deque = deque(maxlen=500)

        # Shadow mode: logs every would-be signal but returns None so no
        # trade is placed. Flip to False when satisfied with shadow accuracy.
        self.shadow_mode = False
        self.shadow_log: deque = deque(maxlen=500)

        # Per-symbol confidence threshold — calibrated against the holdout
        # during _batch_train and persisted to DB. Starts at 0.60 until
        # the first successful calibration replaces it.
        self._confidence_threshold: float = 0.60

        # Live drift tracking — every REVALIDATION_INTERVAL partial_fit calls
        # we re-run the holdout check on the most recent 20% of accumulated
        # candles and suspend signals if accuracy drops below baseline.
        self._live_update_count:    int   = 0
        self._revalidation_interval: int  = 200   # training steps (directional bars) between revalidations
        self._train_steps_since_revalidation: int = 0  # counts directional partial_fit calls
        self._suspended:            bool  = False  # True while revalidation failing
        self._suspended_by_degradation: bool = False  # True when suspended by win rate guard (not candle drift)
        # Store the most recent training data references for revalidation
        self._retrain_df_1m: Optional[pd.DataFrame] = None
        self._retrain_df_5m: Optional[pd.DataFrame] = None

        # Force retrain flag — set externally (e.g. via asa_force_retrain.py) to
        # bypass the 200-bar gate and trigger _batch_train immediately on next candle.
        # Automatically cleared after retrain fires so it doesn't loop.
        self.force_retrain: bool = False

        # Session-relative counter for the partial_fit stride gate (every 20th call).
        # Using a relative counter instead of (target % 20) avoids the absolute-index
        # modulo misfiring on restarts when the rolling df_1m window shifts.
        self._partial_fit_call_counter: int = 0

        # 10-trade revalidation counter — counts closed ASA trades across all
        # phases. Every 10th closed ASA trade triggers an immediate _revalidate
        # pass in record_trade_result, independent of the 200-step candle counter.
        self._asa_closed_trade_count: int = 0

        # Daily Guardian retrain — timestamp (unix) of the last completed
        # _batch_train so the Gaussian stays calibrated to recent market
        # conditions while the PAC/SGD student models are still maturing.
        # Once the student is active (phase 2+) the daily retrain keeps the
        # Guardian fresh as a reliable fallback if the student degrades.
        self._last_batch_retrain_time: float = 0.0
        self._DAILY_RETRAIN_INTERVAL:  float = 3600.0  # 1 hour in seconds

        # Threading guard: prevents concurrent _batch_train executions.
        # Both initial_train (run_in_executor) and update_live retry threads
        # must acquire this lock before entering _batch_train.
        self._training_lock = threading.Lock()
        self._training_in_progress: bool = False

        # Model swap lock: protects inference-critical attributes from being
        # read by get_signal / update_live while _batch_train_inner writes them
        # on a background thread. Held only for the final attribute swap —
        # never during the training computation itself — so the asyncio event
        # loop is never blocked for more than microseconds.
        self._model_lock = threading.Lock()

        # ── GUARDIAN WIN RATE CHECK ───────────────────────────────────────────
        # Tracks real trade outcomes for signals fired in Phase 1 (Guardian
        # alone). Unlike the candle-based _revalidate() which checks feature
        # accuracy every 200 partial_fit steps, this check fires after every
        # GUARDIAN_WIN_RATE_WINDOW closed trades and measures the Guardian's
        # actual monetary performance — the most direct quality signal possible.
        #
        # Outcome: +1 = win (profit > 0), -1 = loss (profit <= 0)
        # Stored as (predicted_direction, outcome) pairs.
        #
        # Thresholds:
        #   GUARDIAN_WIN_RATE_MIN    : floor below which Guardian is suspended.
        #                              Set at 0.55 — if the Guardian wins fewer than
        #                              55% of its last WINDOW trades it pulls back
        #                              immediately before losses compound.
        #   GUARDIAN_WIN_RATE_RESUME : hysteresis band — must recover above this
        #                              before unsuspending (prevents thrashing).
        #                              Set at 0.70 — aligned with HOLDOUT_MIN_ACCURACY
        #                              so the Guardian must demonstrate the same quality
        #                              bar in live trading as it does in holdout validation.
        #   GUARDIAN_WIN_RATE_WINDOW : rolling window of recent trades scored.
        #   GUARDIAN_WIN_RATE_MIN_TRADES : minimum trades before check activates
        #                                  (avoids false alarms on tiny samples).
        self.GUARDIAN_WIN_RATE_MIN       : float = 0.65   # suspend below 65%
        self.GUARDIAN_WIN_RATE_RESUME    : float = 0.75   # unsuspend above 75% — hysteresis prevents thrashing
        self.GUARDIAN_WIN_RATE_WINDOW    : int   = 20     # rolling window size
        self.GUARDIAN_WIN_RATE_MIN_TRADES: int   = 10     # minimum trades to activate check

        # Time-based decay: entries older than this are invisible to the win rate
        # calc so stale losses cannot permanently suppress the Guardian even when
        # shadow probing is producing no new data (e.g. low signal frequency).
        # Acts as a safety net — performance-based unsuspend via shadow probing
        # is always attempted first; decay only resolves a stalemate.
        self.GUARDIAN_DECAY_WINDOW_HOURS : float = 48.0   # hours before an entry ages out

        # Rolling log of Guardian trade outcomes.
        # Each entry: {"dir": str, "win": bool, "ts": float (unix)}
        # Populated by real closed trades (record_guardian_outcome) AND virtual
        # shadow probe outcomes (_resolve_guardian_shadow_probes in update_live).
        self._guardian_trade_log: deque = deque(maxlen=200)

        # Shadow probe queue: holds pending Guardian predictions made while
        # suspended, waiting for their forward window to close so the outcome
        # can be measured against actual price movement and fed back into the
        # win rate tracker.
        # Each entry: {"dir": str, "bar_idx": int, "entry_close": float,
        #              "atr": float, "ts": float, "df_len_at_signal": int}
        self._guardian_shadow_probes: deque = deque(maxlen=100)

        # True while Guardian is suspended by win rate (separate from _suspended).
        # get_signal() checks this flag in Phase 1 before emitting a signal.
        self._guardian_win_rate_suspended: bool = False

        # ── STUDENT WIN RATE SYSTEM ───────────────────────────────────────────
        # The PAC and SGD children unlock by bar count (200/400 updates) but have
        # no win rate check of their own. These variables add the same protection
        # the Guardian has — real closed-trade outcomes gate their authority.
        #
        # Phase unlock requires BOTH:
        #   1. Bar count threshold (200 for Phase 2, 400 for Phase 3)
        #   2. Minimum real closed trades (STUDENT_MIN_TRADES_PHASE2/3)
        #
        # Once active, rolling win rate is checked. If it falls below
        # STUDENT_WIN_RATE_MIN the student is suspended and Phase falls back
        # to the Guardian. Resumes above STUDENT_WIN_RATE_RESUME.
        #
        # Same decay window as Guardian (48h) — stale losses age out.
        self.STUDENT_WIN_RATE_MIN        : float = 0.65   # suspend below 65%
        self.STUDENT_WIN_RATE_RESUME     : float = 0.75   # unsuspend above 75%
        self.STUDENT_WIN_RATE_WINDOW     : int   = 20     # rolling window size
        self.STUDENT_WIN_RATE_MIN_TRADES : int   = 10     # minimum trades before check activates
        self.STUDENT_MIN_TRADES_PHASE2   : int   = 15     # real trades needed to unlock Phase 2
        self.STUDENT_MIN_TRADES_PHASE3   : int   = 30     # real trades needed to unlock Phase 3
        self.STUDENT_DECAY_WINDOW_HOURS  : float = 48.0   # hours before entry ages out

        # Per-phase trade logs — each entry: {"dir": str, "win": bool, "ts": float}
        self._student_trade_log_p2: deque = deque(maxlen=200)  # Phase 2 (PAC+GNB+ET)
        self._student_trade_log_p3: deque = deque(maxlen=200)  # Phase 3 (PAC+SGD+ET)

        # Suspension flags — independent per phase
        self._student_p2_suspended: bool = False
        self._student_p3_suspended: bool = False

        # Cumulative real trade counts per phase (non-decaying — used for unlock gate)
        self._student_p2_trade_count: int = 0
        self._student_p3_trade_count: int = 0

        # ── HMM REGIME OUTCOME TRACKING ──────────────────────────────────────
        # Records the dominant regime at trade entry alongside the win/loss
        # outcome. After REGIME_MIN_TRADES per regime the ASA learns which
        # regimes are profitable and blocks signals in regimes where win rate
        # falls below REGIME_WIN_FLOOR.
        #
        # Gate logic:
        #   < REGIME_MIN_TRADES in current regime → gate open (learning phase)
        #   ≥ REGIME_MIN_TRADES AND win_rate ≥ REGIME_WIN_FLOOR → gate open
        #   ≥ REGIME_MIN_TRADES AND win_rate <  REGIME_WIN_FLOOR → block signal
        #
        # Cleared on full cold-start retrain — new model = new regime definitions.
        # Preserved on hourly retrain — regime map unchanged between hourly fits.
        self.REGIME_MIN_TRADES  : int   = 30    # minimum trades per regime before gate activates
        self.REGIME_WIN_FLOOR   : float = 0.50  # block regime if win rate below 50%
        self.REGIME_DECAY_HOURS : float = 48.0  # entries older than 48h age out — same as Guardian decay window
        self._regime_outcome_log: deque = deque(maxlen=500)  # {"regime": str, "win": bool, "ts": float}

        # ── HOURLY RETRAIN ESCALATION STATE ──────────────────────────────────
        # Tracks consecutive failures and manages the Stage 0→1→2 escalation.
        # All vars use getattr() in update_live for safety but are declared here
        # so the instance always has clean defaults without needing DB restore.
        self._last_hourly_retrain_passed : bool  = True   # set by _batch_train_inner; read by scheduler callback
        self._hourly_fail_count          : int   = 0      # consecutive hourly failures; resets on any success
        self._hourly_suspended           : bool  = False  # True when trading suspended by escalation
        self._hourly_suspend_until       : float = 0.0    # unix timestamp of next 4h retry
        self._hourly_silent_since        : float = 0.0    # unix timestamp when suspension started
        self._hourly_alert_sent          : bool  = False  # True once 24h alert sent this cycle
        self._needs_immediate_save       : bool  = False  # True after escalation cold-start success — triggers immediate DB save

        # ── HMM REGIME MODEL ─────────────────────────────────────────────────
        # _hmm            : fitted GaussianHMM (None until first batch train)
        # _hmm_regime_map : {state_idx: label} sorted by mean ADX after fitting
        # _hmm_posteriors : (3,) float array — current bar posterior probs,
        #                   one per state, ordered [choppy, volatile, trending].
        #                   Defaults to uniform [1/3, 1/3, 1/3] before HMM ready.
        # Extra Trees — batch-trained alongside GaussianNB, frozen between retrains.
        # Learns feature COMBINATIONS that GaussianNB misses (e.g. high ADX AND
        # trending regime AND RSI > 50 together). Must agree with Guardian on
        # direction in Phase 1 and Phase 2 before a signal fires.
        self._extra_trees:     object    = None   # ExtraTreesClassifier, None until first batch train
        # ── Reward Regressor ─────────────────────────────────────────────────
        # Trained in _batch_train alongside ET classifier. Scores setup quality
        # (MFE/ATR - alpha*MAE/ATR) so only high-reward signals fire live trades.
        # ── Quality Classifier (bull and bear, trained in _batch_train) ─────
        self._quality_clf_bull:         object = None   # ExtraTreesClassifier: HIGH vs LOW quality bull
        self._quality_clf_bear:         object = None   # ExtraTreesClassifier: HIGH vs LOW quality bear
        self._quality_thr_bull:         float  = 0.60   # P(HIGH quality) threshold for bull signals
        self._quality_thr_bear:         float  = 0.60   # P(HIGH quality) threshold for bear signals
        self._quality_acc_bull:         float  = 0.0    # holdout accuracy of bull quality classifier
        self._quality_acc_bear:         float  = 0.0    # holdout accuracy of bear quality classifier
        # Per-direction shadow counters — gate activates only when BOTH directions
        # have accumulated enough live observations to validate independently.
        # A single shared counter allowed one-directional markets to satisfy the
        # gate with almost no examples of the other direction.
        self._quality_shadow_bull:      int    = 0      # bull closed trades in shadow mode
        self._quality_shadow_bear:      int    = 0      # bear closed trades in shadow mode
        self._quality_gate_active:      bool   = False  # True once all 3 gate layers pass
        self._quality_gate_notified:    bool   = False  # prevent repeated gate-active notifications
        # Live trade buffer — real ASA entries+exits feed next quality retrain.
        # Each entry: {"x": feature_vector, "dir": "bullish"|"bearish", "reward": float}
        # Capped at 500 — oldest dropped first. Prepended to historical training
        # data at next full batch retrain so quality classifiers learn from
        # actual outcomes, not just historical simulation.
        self._quality_trade_buffer:     object = deque(maxlen=500)
        self._hmm:             object    = None
        self._hmm_regime_map:  dict      = {}
        self._hmm_posteriors:  np.ndarray = np.array([1/3, 1/3, 1/3], dtype=float)
        # Z-score scaler fitted on training obs so HMM features are unit-scaled.
        # Without this ADX (0-100) dominates NATR/EMA_Slope (tiny fractions),
        # turning the HMM into an ADX-only state machine.
        self._hmm_scaler:      object    = None   # sklearn StandardScaler
        # HMM health tracking — set after each ExtraTrees importance check.
        # _hmm_degraded=True means posteriors are neutralised to uniform until
        # a forced retrain recovers importance above HMM_IMPORTANCE_THRESHOLD.
        self._hmm_degraded:    bool      = False
        self._hmm_importance:  float     = 1.0    # last measured avg HMM importance

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE BUILDER
    # Reads columns that compute_indicators + identify_swing_points +
    # identify_fvg have already written. Zero redundant computation.
    # ─────────────────────────────────────────────────────────────────────────
    def _build_features(self, df_1m, df_5m, idx_1m):
        """
        Build ASA feature vector using only columns that exist
        in the dataframe after compute_indicators + swing points + FVG.
        No dependency on check_valid_liquidity_context.
        """
        try:
            # Need enough history for momentum lookbacks
            if idx_1m < 10:
                return None
    
            bar_1m  = df_1m.iloc[idx_1m]
            ts_1m   = df_1m.index[idx_1m]
            # Normalise to tz-naive so comparisons with df_5m.index are always safe,
            # regardless of whether df_5m was produced with or without a timezone.
            if hasattr(ts_1m, 'tzinfo') and ts_1m.tzinfo is not None:
                ts_1m = ts_1m.tz_convert(None)

            # Match to most recent 5m bar at or before this 1m timestamp.
            # Strip tz from df_5m index too so the <= comparison never raises TypeError.
            df_5m_index = df_5m.index
            if hasattr(df_5m_index, 'tz') and df_5m_index.tz is not None:
                df_5m_compare = df_5m.copy()
                df_5m_compare.index = df_5m_compare.index.tz_convert(None)
            else:
                df_5m_compare = df_5m
            df_5m_before = df_5m_compare[df_5m_compare.index <= ts_1m]
            if len(df_5m_before) < 10:
                return None
            bar_5m = df_5m_before.iloc[-1]
            idx_5m = len(df_5m_before) - 1
    
            eps = 1e-9
    
            # ── ATR PERCENTILE HELPER ───────────────────────────────────
            def atr_pct(df, idx, window=100):
                atr_hist = df['ATR'].iloc[max(0, idx-window):idx+1].dropna()
                if len(atr_hist) < 5:
                    return 0.5
                return float((atr_hist < atr_hist.iloc[-1]).mean())
    
            # ── ATR EXPANSION HELPER ────────────────────────────────────
            def atr_expansion(df, idx, fast=5, slow=20):
                if idx < slow:
                    return 1.0
                atr_fast = df['ATR'].iloc[max(0,idx-fast):idx+1].mean()
                atr_slow = df['ATR'].iloc[max(0,idx-slow):idx+1].mean()
                return float(atr_fast / max(atr_slow, eps))
    
            # ── MOMENTUM HELPER ─────────────────────────────────────────
            def momentum(df, idx, n):
                if idx < n:
                    return 0.0
                c_now  = df['close'].iloc[idx]
                c_prev = df['close'].iloc[idx - n]
                return float((c_now / max(c_prev, eps)) - 1.0)
    
            # ── SWING DISTANCE HELPER ───────────────────────────────────
            def swing_distances(df, idx_):
                atr_ = max(df['ATR'].iloc[idx_], eps)
                close_ = df['close'].iloc[idx_]

                # BUG FIX: use fillna(False) to handle NaN/object dtype degradation
                sh_df = df[df['Swing_High'].fillna(False).astype(bool)].iloc[:idx_]
                sl_df = df[df['Swing_Low'].fillna(False).astype(bool)].iloc[:idx_]

                hi_dist = float((sh_df['high'].iloc[-1] - close_) / atr_) \
                          if not sh_df.empty else 0.0
                lo_dist = float((close_ - sl_df['low'].iloc[-1]) / atr_) \
                          if not sl_df.empty else 0.0

                return hi_dist, lo_dist
    
            # ── FVG HELPER ──────────────────────────────────────────────
            def in_fvg(df, idx_):
                close_ = df['close'].iloc[idx_]
                in_bull = 0
                in_bear = 0

                # BUG FIX: scan last 10 active zones instead of just iloc[-1]
                LOOKBACK = 10

                if 'Bullish_FVG_Lower' in df.columns:
                    fvg = df[['Bullish_FVG_Lower','Bullish_FVG_Upper']].iloc[:idx_].dropna()
                    if not fvg.empty:
                        recent = fvg.iloc[-LOOKBACK:]
                        in_bull = int(any(
                            row['Bullish_FVG_Lower'] < close_ < row['Bullish_FVG_Upper']
                            for _, row in recent.iterrows()
                        ))

                if 'Bearish_FVG_Lower' in df.columns:
                    fvg = df[['Bearish_FVG_Lower','Bearish_FVG_Upper']].iloc[:idx_].dropna()
                    if not fvg.empty:
                        recent = fvg.iloc[-LOOKBACK:]
                        in_bear = int(any(
                            row['Bearish_FVG_Lower'] < close_ < row['Bearish_FVG_Upper']
                            for _, row in recent.iterrows()
                        ))

                return in_bull, in_bear
    
            # ── CANDLE SHAPE HELPER ─────────────────────────────────────
            def candle_shape(bar):
                total = bar['high'] - bar['low']
                if total < eps:
                    # BUG FIX: was returning 3 values; caller unpacks 4 → crash on doji
                    return 0.5, 0.0, 0.0, 0.5
                body       = abs(bar['close'] - bar['open']) / total
                upper_wick = (bar['high'] - max(bar['open'], bar['close'])) / total
                lower_wick = (min(bar['open'], bar['close']) - bar['low']) / total
                close_pos  = (bar['close'] - bar['low']) / total
                return body, upper_wick, lower_wick, close_pos
    
            # ── DI SPREAD ───────────────────────────────────────────────
            def di_spread(bar):
                if '+DI' in bar.index and '-DI' in bar.index:
                    return float((bar['+DI'] - bar['-DI']) / 100.0)
                return 0.0
    
            # ── BOLLINGER BAND POSITION ─────────────────────────────────
            def bb_position(df, idx_, window=20, num_std=2.0):
                """
                Where is close within the Bollinger Band envelope?
                  (close - lower_band) / (upper_band - lower_band)
                Returns a value near 0 at the lower band, 0.5 at the mean,
                1.0 at the upper band.  Clipped to [-0.5, 1.5] for outliers.
                Falls back to 0.5 (neutral) when band width collapses to zero
                (e.g. during warm-up or flat market).
                """
                start = max(0, idx_ - window + 1)
                closes = df['close'].iloc[start: idx_ + 1]
                if len(closes) < 5:
                    return 0.5
                mean = closes.mean()
                std  = closes.std(ddof=1)
                if std < eps:
                    return 0.5
                upper = mean + num_std * std
                lower = mean - num_std * std
                band_width = upper - lower
                pos = (df['close'].iloc[idx_] - lower) / band_width
                return float(np.clip(pos, -0.5, 1.5))

            # ── REGRESSION R² ───────────────────────────────────────────
            def slope_r2(df, idx_, n=10):
                """
                Goodness-of-fit (R²) of an OLS linear regression of close
                over the last n bars.  Range [0, 1].
                  R² ≈ 1  → clean directional trend
                  R² ≈ 0  → noisy / random-walk price action
                Complements price_slope_fast: same slope magnitude, different
                R² distinguishes a structured move from random displacement.
                """
                if idx_ < n - 1:
                    return 0.0
                arr = df['close'].values[idx_ - n + 1: idx_ + 1]
                x   = np.arange(n, dtype=float)
                # OLS coefficients
                x_mean = x.mean()
                y_mean = arr.mean()
                ss_xy  = ((x - x_mean) * (arr - y_mean)).sum()
                ss_xx  = ((x - x_mean) ** 2).sum()
                if ss_xx < eps:
                    return 0.0
                b1    = ss_xy / ss_xx
                b0    = y_mean - b1 * x_mean
                y_hat = b0 + b1 * x
                ss_res = ((arr - y_hat) ** 2).sum()
                ss_tot = ((arr - y_mean) ** 2).sum()
                if ss_tot < eps:
                    return 1.0   # perfectly flat — fits perfectly by definition
                return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))

            # ── CANDLE RUN ──────────────────────────────────────────────
            def candle_run(df, idx_, max_run=5):
                """
                Count of consecutive same-direction closes ending at idx_.
                  Positive → bullish streak (close > prev close each bar)
                  Negative → bearish streak (close < prev close each bar)
                  Zero     → reversal or unchanged close
                Capped at ±max_run to limit scale.
                """
                closes = df['close'].values
                if idx_ < 1:
                    return 0
                direction = np.sign(closes[idx_] - closes[idx_ - 1])
                if direction == 0:
                    return 0
                run = 1
                for i in range(idx_ - 1, max(0, idx_ - max_run), -1):
                    if i < 1:
                        break
                    if np.sign(closes[i] - closes[i - 1]) == direction:
                        run += 1
                    else:
                        break
                return int(direction * run)

            # ── RSI DEV ─────────────────────────────────────────────────
            def rsi_dev(df, idx_, window=21):
                if 'RSI_14' not in df.columns:
                    return 0.0
                rsi_hist = df['RSI_14'].iloc[max(0,idx_-window):idx_+1]
                return float(df['RSI_14'].iloc[idx_] - rsi_hist.mean())
    
            # ────────────────────────────────────────────────────────────
            # BUILD FEATURES
            # ────────────────────────────────────────────────────────────
    
            atr_1m  = max(float(bar_1m['ATR']) if 'ATR' in bar_1m.index and not np.isnan(bar_1m['ATR']) else eps, eps)
            atr_5m  = max(float(bar_5m['ATR']) if 'ATR' in bar_5m.index and not np.isnan(bar_5m['ATR']) else eps, eps)

            # If ATR is not meaningful (warm-up bars) skip this bar entirely
            if atr_1m <= eps or atr_5m <= eps:
                return None
    
            # Candle shapes
            body_1m, uw_1m, lw_1m, cp_1m = candle_shape(bar_1m)
            body_5m, uw_5m, lw_5m, cp_5m = candle_shape(bar_5m)
    
            # Swing distances on 5m
            sh_dist_5m, sl_dist_5m = swing_distances(df_5m_before, idx_5m)
    
            # FVG
            in_bull_fvg, in_bear_fvg = in_fvg(df_5m_before, idx_5m)
    
            # EMA spreads
            # BUG FIX #8: pandas Series.get() can return None when key is missing.
            def sget(bar, key, default=0.0):
                """Safe Series accessor that always honours the default."""
                val = bar[key] if key in bar.index else default
                return default if (val is None or (isinstance(val, float) and np.isnan(val))) else val

            # ── PURE PRICE TREND FEATURES (replaces EMA 20/50/200) ─────────
            # Fast slope: linear regression over last 10 bars of close
            def price_slope(df, idx_, fast=10, slow=30):
                """Normalised regression slope of close over fast/slow windows."""
                atr_ = max(df['ATR'].iloc[idx_], eps)
                closes = df['close'].values
                def _slope(n):
                    if idx_ < n - 1:
                        return 0.0
                    arr = closes[idx_ - n + 1: idx_ + 1]
                    x = np.arange(n, dtype=float)
                    s = np.polyfit(x, arr, 1)[0]
                    return float(np.clip(s / atr_, -3.0, 3.0))
                return _slope(fast), _slope(slow)

            def price_roc(df, idx_, n=5):
                """Rate of change: (close[i] - close[i-n]) / ATR."""
                if idx_ < n:
                    return 0.0
                atr_ = max(df['ATR'].iloc[idx_], eps)
                return float(np.clip((df['close'].iloc[idx_] - df['close'].iloc[idx_ - n]) / atr_, -5.0, 5.0))

            def close_vs_range_mid(df, idx_, n=20):
                """
                How far is close from the midpoint of the recent N-bar high/low range,
                normalised by ATR.  Positive = above midpoint (bullish), negative = below.
                """
                atr_ = max(df['ATR'].iloc[idx_], eps)
                lo = n - 1
                if idx_ < lo:
                    lo = idx_
                recent = df.iloc[idx_ - lo: idx_ + 1]
                rng_mid = (recent['high'].max() + recent['low'].min()) / 2.0
                return float(np.clip((df['close'].iloc[idx_] - rng_mid) / atr_, -5.0, 5.0))

            price_slope_fast_5m, _ = price_slope(df_5m_before, idx_5m)
            price_roc_5m     = price_roc(df_5m_before, idx_5m)
            # close_vs_mid_5m removed — replaced by ctx_structural_bias

            price_slope_fast_1m, _ = price_slope(df_1m, idx_1m)
            close_vs_mid_1m  = close_vs_range_mid(df_1m, idx_1m)

            # New features
            bb_pos_5m        = bb_position(df_5m_before, idx_5m)
            bb_pos_1m        = bb_position(df_1m, idx_1m)
            # r2_5m removed — replaced by ctx_entropy
            r2_1m            = slope_r2(df_1m, idx_1m)
            candle_run_1m    = candle_run(df_1m, idx_1m)

            # FIX: rsi_1m / rsi_5m extracted here so price_rsi_agree_5m can use them.
            # Previously these were assigned 13 lines later causing UnboundLocalError
            # on every _build_features call — silently killing the entire ASA.
            rsi_1m = sget(bar_1m, 'RSI_14', 50.0)
            rsi_5m = sget(bar_5m, 'RSI_14', 50.0)

            # price_rsi_agreement: +1 when price slope and RSI both point same direction
            # uses sign of slope × (RSI − 50); RSI > 50 = bullish momentum bias
            _rsi5_dev = rsi_5m - 50.0
            price_rsi_agree_5m = float(np.sign(price_slope_fast_5m * _rsi5_dev)) if (price_slope_fast_5m != 0 and _rsi5_dev != 0) else 0.0

            # Momentum
            mom3_5m  = momentum(df_5m_before, idx_5m, 3)
            mom3_1m  = momentum(df_1m, idx_1m, 3)

            # ATR stats — atr_pct_5m removed (replaced by ctx_efficiency)
            atr_pct_1m   = atr_pct(df_1m, idx_1m)
            atr_exp_5m   = atr_expansion(df_5m_before, idx_5m)
            atr_exp_1m   = atr_expansion(df_1m, idx_1m)

            # tf_rsi_spread: rsi_1m and rsi_5m already extracted above
            tf_rsi_spread = float((rsi_1m - rsi_5m) / 100.0)

            di_spread_5m = di_spread(bar_5m)
            di_spread_1m = di_spread(bar_1m)

            # Time encoding
            t_norm   = (ts_1m.hour * 60 + ts_1m.minute) / 1440.0
            sin_time = float(np.sin(2 * np.pi * t_norm))
            cos_time = float(np.cos(2 * np.pi * t_norm))

            # ── CONTEXT FEATURES ────────────────────────────────────────────
            # Computed from the same df_5m_before slice (ends at idx_5m) so
            # there is zero future leakage — identical data slice used in
            # training, validation, and live inference.
            # All functions called here are pure module-level helpers with no
            # side effects on self — safe to call 246× across training bars.
            # Guard: 100 bars minimum — _calculate_regime_metrics uses
            # ewm(span=100) and tail(60); below 100 bars those are unreliable.
            ctx_efficiency      = 0.5
            ctx_structural_bias = 0.0
            ctx_entropy         = 0.5
            _ctx_ready          = False   # True only when real values are computed
            try:
                if len(df_5m_before) >= 100:
                    _atr_ser_ctx  = _calculate_or_extract_atr(df_5m_before, 14)
                    _cur_atr_ctx  = max(float(_atr_ser_ctx.iloc[-1]), 1e-9)
                    _atr_pct_ctx  = _calculate_percentile(_atr_ser_ctx, 100, _cur_atr_ctx)

                    _reg_metrics  = _calculate_regime_metrics(
                        df_5m_before, _atr_ser_ctx, _cur_atr_ctx, lookback_window=100
                    )
                    ctx_efficiency = float(np.clip(_reg_metrics["efficiency"], 0.0, 1.0))

                    _reg_state    = _classify_regime(
                        atr_percentile   = _atr_pct_ctx,
                        comp_percentile  = _reg_metrics["comp_percentile"],
                        atr_slope        = _reg_metrics["atr_slope"],
                        trend_percentile = _reg_metrics["trend_percentile"],
                        efficiency       = _reg_metrics["efficiency"],
                        spread_velocity  = _reg_metrics["spread_velocity"],
                        thresholds       = RegimeThresholds()
                    )
                    _modifiers    = _get_regime_modifiers(_reg_state)
                    _dyn_thr      = _calculate_dynamic_thresholds(
                        _atr_pct_ctx, _modifiers, ThresholdScaling()
                    )

                    # BOS structure — swing points already on df_5m_before
                    # (identify_swing_points called upstream in check_trade_signal)
                    _bull_str     = _get_bos_structure(
                        df_5m_before, "bull",
                        swing_lookback = 20,
                        current_atr    = _cur_atr_ctx,
                        k_threshold    = _dyn_thr["k_threshold"]
                    )
                    _bear_str     = _get_bos_structure(
                        df_5m_before, "bear",
                        swing_lookback = 20,
                        current_atr    = _cur_atr_ctx,
                        k_threshold    = _dyn_thr["k_threshold"]
                    )
                    _bull_disp    = _normalize_displacement(
                        _bull_str["displacement"], _dyn_thr["k_threshold"], cap=3.0
                    )
                    _bear_disp    = _normalize_displacement(
                        _bear_str["displacement"], _dyn_thr["k_threshold"], cap=3.0
                    )

                    _sig_price    = float(df_5m_before["close"].iloc[-1])
                    _fvg_bull     = _get_fvg_gradient(df_5m_before, _sig_price, "bull", 50)
                    _fvg_bear     = _get_fvg_gradient(df_5m_before, _sig_price, "bear", 50)
                    _str_trend    = _get_structural_trend(
                        df_5m_before, swing_lookback=20, min_swings=2
                    )

                    _chop         = _dyn_thr["chop_factor"]
                    _sw           = _modifiers["structure_weight"]
                    _fvg_const    = FVGConstants()
                    _fw           = (
                        _fvg_const.BASE_FVG_WEIGHT
                        + _atr_pct_ctx * _fvg_const.FVG_WEIGHT_MULTIPLIER
                    ) * _modifiers["fvg_weight"]

                    _bull_w = (_bull_disp * _sw + _fvg_bull * _fw) * _chop
                    _bear_w = (_bear_disp * _sw + _fvg_bear * _fw) * _chop

                    _ent_metrics  = _calculate_enhanced_entropy(
                        _bull_w, _bear_w,
                        _bull_disp, _bear_disp,
                        _fvg_bull, _fvg_bear,
                        _reg_state, _str_trend
                    )

                    _total_str    = _bull_w + _bear_w + 1e-9
                    ctx_structural_bias = float(
                        np.clip((_bull_w - _bear_w) / _total_str, -1.0, 1.0)
                    )
                    ctx_entropy   = float(np.clip(_ent_metrics["composite_entropy"], 0.0, 1.0))
                    _ctx_ready    = True   # all three values are real — bar is usable

            except Exception as _ctx_err:
                # Non-fatal — defaults already set, _ctx_ready stays False.
                print(f"[ASA CTX FEAT] {self.symbol}: {_ctx_err}")
            # ── END CONTEXT FEATURES ────────────────────────────────────────

            # Skip bars where context features couldn't be computed.
            # Returning None causes the training loop to drop this bar entirely,
            # preventing fake default values from corrupting GaussianNB's variance
            # estimates for ctx_efficiency, ctx_structural_bias, ctx_entropy.
            if not _ctx_ready:
                return None

            return {
                # 5m
                "5m_adx":                     float(np.clip(sget(bar_5m,'ADX',0), 0, 100)),
                "5m_di_spread":               float(np.clip(di_spread_5m, -1, 1)),
                "5m_rsi":                     float(np.clip(rsi_5m, 0, 100)),
                "5m_price_slope_fast":        float(np.clip(price_slope_fast_5m, -3, 3)),
                "5m_momentum_3":              float(np.clip(mom3_5m, -0.05, 0.05)),
                "ctx_efficiency":             ctx_efficiency,
                "5m_atr_expansion":           float(np.clip(atr_exp_5m, 0, 5)),
                "ctx_structural_bias":        ctx_structural_bias,
                "5m_close_position_in_range": cp_5m,
                "5m_body_ratio":              body_5m,
                "5m_in_bull_fvg":             float(in_bull_fvg),
                "5m_in_bear_fvg":             float(in_bear_fvg),
                "5m_swing_hi_dist":           float(np.clip(sh_dist_5m, -5, 5)),
                "5m_swing_lo_dist":           float(np.clip(sl_dist_5m, -5, 5)),
                "5m_bb_position":             bb_pos_5m,
                "ctx_entropy":                ctx_entropy,
                "5m_price_rsi_agreement":     price_rsi_agree_5m,
                # 1m
                "1m_rsi_dev":                 float(np.clip(rsi_dev(df_1m, idx_1m), -30, 30)),
                "1m_di_spread":               float(np.clip(di_spread_1m, -1, 1)),
                "1m_price_slope_fast":        float(np.clip(price_slope_fast_1m, -3, 3)),
                "1m_momentum_3":              float(np.clip(mom3_1m, -0.05, 0.05)),
                "1m_atr_percentile":          atr_pct_1m,
                "1m_atr_expansion":           float(np.clip(atr_exp_1m, 0, 5)),
                "1m_close_vs_range_mid":      float(np.clip(close_vs_mid_1m, -5, 5)),
                "1m_close_position_in_range": cp_1m,
                "1m_body_ratio":              body_1m,
                "1m_normalized_range":        float(np.clip((bar_1m['high'] - bar_1m['low']) / atr_1m, 0, 5)),
                "1m_bb_position":             bb_pos_1m,
                "1m_candle_run":              float(np.clip(candle_run_1m, -5, 5)),
                "1m_slope_r2":                r2_1m,
                # cross-tf
                "tf_rsi_spread":              float(np.clip(tf_rsi_spread, -1.0, 1.0)),
                "tf_atr_ratio":               float(np.clip(atr_1m / atr_5m, 0, 5)),
                # time
                "sin_time":                   sin_time,
                "cos_time":                   cos_time,
            }
    
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[ASA FEATURES ERROR] {self.symbol}: {e}\n{tb}")
            send_notification(
                f"🔴 [ASA FEATURES ERROR] {self.symbol}\n"
                f"{type(e).__name__}: {str(e)[:300]}\n"
                f"Traceback (last line):\n{tb.strip().splitlines()[-1]}"
            )
            return None
    # ─────────────────────────────────────────────────────────────────────────
    # LABELLING
    # Scans forward bar-by-bar rather than using a fixed N-bar window.
    # This is crucial: a move that takes 8 bars gets the same label as one
    # that takes 25 bars — what matters is the quality of the move, not speed.
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _label_bar(
        df_1m: pd.DataFrame,
        idx_1m: int,
        min_mfe_atr: float = None,   # defaults to AutonomousStrategyAgent.LABEL_MIN_MFE
        max_mae_atr: float = None,   # defaults to AutonomousStrategyAgent.LABEL_MAX_MAE
        max_bars:    int   = None,   # defaults to AutonomousStrategyAgent.LABEL_MAX_BARS
    ) -> int:
        """
        Returns
        -------
         1  clean bullish setup
        -1  clean bearish setup
         0  no valid setup

        Direction-first labelling logic:
        ─────────────────────────────────
        1. Scan forward bar by bar tracking running_up and running_dn separately.
        2. Whichever side reaches MFE first determines the direction.
        3. MAE is only checked on the WINNING side's path — i.e. how much the
           price moved against the trade BEFORE the MFE target was reached.
           A wick in the opposite direction after the MFE is already hit is
           irrelevant — we would have exited at the target.
        4. If neither side hits MFE within max_bars → label = 0.

        NOTE: The min_bars guard (previously: reject if MFE hit in < N bars) has
        been removed. On Volatility indices a genuine 2-ATR impulse can complete
        in 1–2 bars — these are the highest-quality setups and should be labelled
        positively, not zeroed out. Quality is fully captured by the MAE constraint.
        """
        if min_mfe_atr is None:
            min_mfe_atr = AutonomousStrategyAgent.LABEL_MIN_MFE
        if max_mae_atr is None:
            max_mae_atr = AutonomousStrategyAgent.LABEL_MAX_MAE
        if max_bars is None:
            max_bars = AutonomousStrategyAgent.LABEL_MAX_BARS

        if idx_1m + max_bars >= len(df_1m):
            return 0

        close = float(df_1m["close"].iloc[idx_1m])
        atr   = float(df_1m["ATR"].iloc[idx_1m])
        if atr <= 0 or np.isnan(atr):
            return 0

        running_up = 0.0   # max upside excursion from entry close
        running_dn = 0.0   # max downside excursion from entry close

        for i in range(idx_1m + 1, idx_1m + max_bars + 1):
            bar = df_1m.iloc[i]

            high_excursion = (bar["high"] - close) / atr
            low_excursion  = (close - bar["low"])  / atr

            running_up = max(running_up, high_excursion)
            running_dn = max(running_dn, low_excursion)

            # ── BULL: upside hits MFE first ──────────────────────────────────
            if running_up >= min_mfe_atr:
                # MAE = worst adverse (downside) excursion on the path to the bull target
                if running_dn <= max_mae_atr:
                    return 1   # clean bull move
                return 0       # hit target but too much downside on the way

            # ── BEAR: downside hits MFE first ────────────────────────────────
            if running_dn >= min_mfe_atr:
                # MAE = worst adverse (upside) excursion on the path to the bear target
                if running_up <= max_mae_atr:
                    return -1  # clean bear move
                return 0       # hit target but too much upside on the way

        return 0   # max_bars elapsed — neither target reached

    # ─────────────────────────────────────────────────────────────────────────
    # BATCH TRAINING — called once at startup from monitor_Sniper
    # Runs in a background executor thread so the event loop is never blocked.
    # ─────────────────────────────────────────────────────────────────────────

    async def initial_train(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame):
        """
        Non-blocking batch train on full history.
        Rule-based and exit learner start immediately.
        ASA joins silently when the thread completes (~3-8 seconds).
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._batch_train, df_1m.copy(), df_5m.copy())

    # ─────────────────────────────────────────────────────────────────────────
    # HMM REGIME MODEL
    # ─────────────────────────────────────────────────────────────────────────

    def _build_hmm_obs(self, df: pd.DataFrame) -> np.ndarray:
        """
        Build HMM observation matrix from HMM_FEATURES columns.
        Missing columns are zero-filled. Returns shape (n_bars, n_hmm_features).
        """
        cols = []
        for col in self.HMM_FEATURES:
            if col in df.columns:
                cols.append(df[col].ffill().fillna(0.0).values.astype(float))
            else:
                cols.append(np.zeros(len(df), dtype=float))
        return np.column_stack(cols)

    def _scale_hmm_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Apply the fitted _hmm_scaler to an observation matrix.
        Returns the raw obs unchanged if the scaler is not yet fitted.
        Always call _build_hmm_obs first, then pass the result here.
        """
        if self._hmm_scaler is None:
            return obs
        return self._hmm_scaler.transform(obs)

    def _train_hmm(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame = None) -> bool:
        """
        Fit a GaussianHMM on 5m bars (preferred) or fall back to 1m bars.
        5m bars give cleaner regime transitions with less microstructure noise,
        making choppy/volatile/trending states more distinct and informative.
        Decoding (posteriors) still runs on 1m bars for feature alignment.
        States are sorted by a 2D composite rule for stable, correct labelling:
          choppy   : lowest combined (ADX + NATR) scaled mean — quiet, directionless
          volatile : of the remaining two, highest NATR scaled mean — high vol, no trend
          trending : remaining state — highest ADX, clear directional move
        Stores _hmm and _hmm_regime_map. Returns True on success.
        """
        try:
            # Prefer 5m bars for fitting — cleaner regime transitions, less noise.
            # Fall back to 1m if 5m is unavailable or too short.
            df_fit = df_5m if (df_5m is not None and len(df_5m) >= 500) else df_1m
            tf_label = "5m" if df_fit is df_5m else "1m"

            if len(df_fit) < 500:
                print(f"[HMM] {self.symbol}: need 500 bars, have {len(df_fit)} ({tf_label}). Skipping.")
                return False

            obs = self._build_hmm_obs(df_fit)
            valid = np.all(np.isfinite(obs), axis=1)
            obs_clean = obs[valid]
            if len(obs_clean) < 500:
                return False

            print(f"[HMM] {self.symbol}: fitting on {tf_label} bars ({len(obs_clean)} clean obs)")

            # Fit StandardScaler on training observations so all HMM features
            # are unit-scaled before fitting. Without this ADX (0-100) dominates
            # NATR and EMA_Slope (small fractions), making the HMM an ADX-only
            # state machine that ignores the other regime signals entirely.
            from sklearn.preprocessing import StandardScaler as _SS
            scaler = _SS()
            obs_scaled = scaler.fit_transform(obs_clean)
            # Stage the scaler under a private name — the final swap into
            # self._hmm_scaler happens inside the _model_lock in _batch_train_inner
            # so _decode_hmm_posteriors never reads a new HMM with an old scaler.
            self._new_hmm_scaler = scaler

            hmm = GaussianHMM(
                n_components    = self.HMM_N_REGIMES,
                covariance_type = "diag",   # diag: stable on collinear financial features — full risks singular matrix crashes
                n_iter          = 100,      # 300 → 100: if EM hasn't converged in 100 steps it's fitting noise
                random_state    = 42,
                tol             = 1e-3,     # relaxed from 1e-4 — delta of ~1e-7 is numerical noise not real divergence
            )
            # Force threading backend — LOKY_MAX_CPU_COUNT=1 is already set
            # at module import time (line 50). The parallel_backend context
            # manager is kept as a belt-and-braces guard for the fit() call.
            with joblib.parallel_backend("threading", n_jobs=1):
                hmm.fit(obs_scaled)

            # ── 2D COMPOSITE STATE SORTING ────────────────────────────────────
            # Pure ADX sorting mislabels high-volatility/low-trend whipping markets
            # as "choppy" because they have low ADX. Use a 2-step sort instead:
            #   Step 1 — Choppy : state with lowest combined (ADX + NATR) scaled mean.
            #                     Genuinely quiet, directionless bars sit at the bottom
            #                     of both dimensions simultaneously.
            #   Step 2 — Volatile: of the remaining two states, the one with the
            #                     highest scaled NATR mean (high volatility, unclear trend).
            #   Step 3 — Trending: the remaining state (highest ADX, clear direction).
            # All comparisons use scaled means so ADX (0-100) doesn't dominate NATR.
            adx_idx  = self.HMM_FEATURES.index("ADX")  if "ADX"  in self.HMM_FEATURES else 0
            natr_idx = self.HMM_FEATURES.index("NATR") if "NATR" in self.HMM_FEATURES else 0

            scaled_means = hmm.means_   # already in StandardScaler space
            combined     = scaled_means[:, adx_idx] + scaled_means[:, natr_idx]
            choppy_state = int(np.argmin(combined))                        # lowest ADX+NATR

            remaining    = [i for i in range(self.HMM_N_REGIMES) if i != choppy_state]
            volatile_state  = remaining[int(np.argmax(scaled_means[remaining, natr_idx]))]  # highest NATR
            trending_state  = [i for i in remaining if i != volatile_state][0]              # highest ADX

            regime_map = {
                choppy_state:   "choppy",
                volatile_state: "volatile",
                trending_state: "trending",
            }

            # Stage HMM under private names — the lock swap in _batch_train_inner
            # will atomically publish all three to self._hmm / _hmm_regime_map / _hmm_scaler.
            # This prevents _decode_hmm_posteriors (event loop) from observing a new
            # HMM with an old regime_map or scaler between these two writes.
            self._new_hmm            = hmm
            self._new_hmm_regime_map = regime_map

            # Decode using the staged objects directly so posteriors are available
            # immediately after training completes (before the lock swap fires).
            # Temporarily substitute so _decode_hmm_posteriors can use them.
            _prev_hmm        = getattr(self, "_hmm", None)
            _prev_regime_map = getattr(self, "_hmm_regime_map", {})
            _prev_scaler     = getattr(self, "_hmm_scaler", None)
            self._hmm            = hmm
            self._hmm_regime_map = regime_map
            self._hmm_scaler     = self._new_hmm_scaler
            self._decode_hmm_posteriors(df_1m, df_5m=df_5m)
            # Revert to old objects — the lock swap below will re-publish the new ones.
            self._hmm            = _prev_hmm
            self._hmm_regime_map = _prev_regime_map
            self._hmm_scaler     = _prev_scaler

            summary = ", ".join(f"state{k}={v}" for k, v in regime_map.items())
            print(f"[HMM] {self.symbol}: trained | {summary} | current posteriors={np.round(self._hmm_posteriors, 2)}")
            return True

        except Exception as e:
            tb = traceback.format_exc()
            print(f"[HMM] {self.symbol}: training failed — {e}\n{tb}")
            send_notification(
                f"🔴 [HMM TRAIN ERROR] {self.symbol}\n"
                f"{type(e).__name__}: {str(e)[:300]}\n"
                f"Traceback (last line):\n{tb.strip().splitlines()[-1]}"
            )
            # Stage None so the lock swap in _batch_train_inner disables the HMM cleanly.
            self._new_hmm            = None
            self._new_hmm_regime_map = {}
            self._new_hmm_scaler     = None
            return False

    def _decode_hmm_posteriors(self, df_1m: pd.DataFrame, window: int = 50,
                               df_5m: pd.DataFrame = None) -> None:
        """
        Decode posterior probabilities for the most recent bar using the last
        `window` bars (fast — no retraining). Updates _hmm_posteriors in place.

        IMPORTANT: decoding runs on 5m bars (df_5m) when available so it stays
        in the same feature space the HMM was trained on. Using 1m bars with a
        5m-fitted scaler pushes all observations into the high-NATR (volatile)
        cluster because 1m NATR distribution differs from 5m NATR distribution.
        Falls back to 1m only if df_5m is None or too short.

        _hmm_posteriors is always ordered [choppy, volatile, trending] regardless
        of the raw HMM state indices, using _hmm_regime_map to re-order.
        This makes the feature vector semantically consistent across retrains
        even if the HMM assigns different state indices to the same regime.

        If _hmm_degraded=True the HMM importance was below threshold and a forced
        retrain failed — posteriors stay at uniform [1/3, 1/3, 1/3] until the
        next 2h retrain recovers the HMM. This prevents degraded regime signals
        from actively misleading the Guardian and ExtraTrees.
        """
        if self._hmm is None or getattr(self, "_hmm_degraded", False):
            return
        try:
            # Use 5m bars when available — same space as HMM training.
            # 1m NATR/ADX distributions differ from 5m, causing the 5m-fitted
            # scaler to project all 1m bars into the volatile cluster.
            df_decode = df_5m if (df_5m is not None and len(df_5m) >= 5) else df_1m
            df_slice  = df_decode.iloc[-window:] if len(df_decode) >= window else df_decode
            obs       = self._build_hmm_obs(df_slice)
            valid     = np.all(np.isfinite(obs), axis=1)
            obs_clean = obs[valid]
            if len(obs_clean) < 5:
                return

            # predict_proba returns shape (n_bars, n_states)
            raw_posteriors  = self._hmm.predict_proba(self._scale_hmm_obs(obs_clean))
            last_posteriors = raw_posteriors[-1]   # most recent bar, shape (n_states,)

            # Re-order into fixed [choppy, volatile, trending] slots
            ordered = np.array([1/3, 1/3, 1/3], dtype=float)
            label_to_slot = {"choppy": 0, "volatile": 1, "trending": 2}
            for state_idx, label in self._hmm_regime_map.items():
                slot = label_to_slot.get(label)
                if slot is not None:
                    ordered[slot] = float(last_posteriors[state_idx])

            self._hmm_posteriors = ordered

        except Exception as e:
            print(f"[HMM] {self.symbol}: posterior decode failed — {e}")

    def _get_hmm_posteriors_for_bar(self, df_1m: pd.DataFrame, bar_idx: int,
                                    df_5m: pd.DataFrame = None) -> np.ndarray:
        """
        Return the [choppy, volatile, trending] posterior probabilities
        for a specific historical bar_idx. Used during batch training to
        inject regime context into every training sample.

        Uses df_5m when available so the HMM operates in the same feature
        space it was trained on. The 1m timestamp at bar_idx is used to
        locate the corresponding 5m window (all 5m bars up to that time).
        Falls back to df_1m if df_5m is None or the timestamp lookup fails.

        Returns uniform [1/3, 1/3, 1/3] if HMM not ready or degraded.
        """
        if self._hmm is None or getattr(self, "_hmm_degraded", False):
            return np.array([1/3, 1/3, 1/3], dtype=float)
        # Bounds check: bar_idx must be within valid range
        if bar_idx < 0 or bar_idx >= len(df_1m):
            return np.array([1/3, 1/3, 1/3], dtype=float)
        try:
            # Use 5m bars aligned to the 1m bar timestamp when available.
            # This keeps the HMM in the same feature space as training.
            df_slice = None
            if df_5m is not None and len(df_5m) >= 5:
                try:
                    bar_ts  = df_1m.index[bar_idx]
                    # All 5m bars whose close time is <= this 1m bar
                    df_5m_up_to = df_5m[df_5m.index <= bar_ts]
                    if len(df_5m_up_to) >= 5:
                        df_slice = df_5m_up_to.iloc[-50:]  # last 50 5m bars
                except Exception:
                    df_slice = None  # fall through to 1m

            if df_slice is None:
                # Fallback: 1m window ending at bar_idx
                start    = max(0, bar_idx - 49)
                df_slice = df_1m.iloc[start: bar_idx + 1]

            obs       = self._build_hmm_obs(df_slice)
            valid     = np.all(np.isfinite(obs), axis=1)
            obs_clean = obs[valid]
            if len(obs_clean) < 5:
                return np.array([1/3, 1/3, 1/3], dtype=float)

            raw_post    = self._hmm.predict_proba(self._scale_hmm_obs(obs_clean))
            last_post   = raw_post[-1]

            ordered = np.array([1/3, 1/3, 1/3], dtype=float)
            label_to_slot = {"choppy": 0, "volatile": 1, "trending": 2}
            for state_idx, label in self._hmm_regime_map.items():
                slot = label_to_slot.get(label)
                if slot is not None:
                    ordered[slot] = float(last_post[state_idx])
            return ordered
        except Exception:
            return np.array([1/3, 1/3, 1/3], dtype=float)

    def _batch_train(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame, force: bool = False):
        # ── RACE CONDITION GUARD ─────────────────────────────────────────────
        # If model_ready is already True it means _load_asa() succeeded and
        # restored trained weights + normalizer state from MongoDB.
        # Running clf.fit() here would wipe those weights — skip UNLESS this
        # is an intentional retrain (force=True, e.g. daily Guardian refresh).
        if self.model_ready and not force:
            print(f"[ASA] {self.symbol}: model loaded from DB — skipping cold-start batch train.")
            return

        # ── CONCURRENCY GUARD ────────────────────────────────────────────────
        # Prevent multiple threads from running _batch_train simultaneously.
        # This can happen when update_live spawns a retry thread while a previous
        # thread (from initial_train or an earlier retry) is still running.
        # We use a non-blocking acquire so the caller returns immediately rather
        # than queueing — queueing would run stale data after the first finishes.
        acquired = self._training_lock.acquire(blocking=False)
        if not acquired:
            print(f"[ASA] {self.symbol}: _batch_train already in progress — skipping duplicate call.")
            return
        self._training_in_progress = True
        try:
            self._batch_train_inner(df_1m, df_5m, guardian_only=force, quality_only=force)
        finally:
            self._training_in_progress = False
            self._training_lock.release()

    def _batch_train_inner(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame, guardian_only: bool = False, quality_only: bool = False):
        """
        Actual training logic — only called when the training lock is held.

        guardian_only=True, quality_only=False  (legacy Guardian-only path):
            Only the GaussianNB Guardian is retrained and replaced.
            Students, ET, quality classifiers, normalizer, and phase counter
            are all left untouched.

        guardian_only=True, quality_only=True  (hourly retrain path):
            GaussianNB Guardian + ExtraTrees + quality classifiers (bull/bear)
            are all retrained and replaced atomically.
            Students (SGD/PAC), normalizer, live counters, and tuned label
            params are preserved — live adaptation is NOT regressed.

        guardian_only=False (cold-start / degradation path):
            Full retrain — everything is replaced including students,
            normalizer, and phase counter.
        """

        try:
            # ── DATA GATE: require 5000 bars before training ─────────────────
            # Below this threshold the label pool is too thin and the feature-to-
            # label ratio is too high, guaranteeing over-fit on noise.
            MIN_BARS_REQUIRED = 5000
            if len(df_1m) < MIN_BARS_REQUIRED:
                print(
                    f"[ASA] {self.symbol}: only {len(df_1m)} bars — need {MIN_BARS_REQUIRED} "
                    f"before training. Staying inactive until live data accumulates."
                )
                return

            # Defensively ensure swing points and FVG columns exist.
            if "Swing_High" not in df_1m.columns:
                df_1m = identify_swing_points(df_1m)
            if "Swing_High" not in df_5m.columns:
                df_5m = identify_swing_points(df_5m)
            if "Bullish_FVG_Lower" not in df_5m.columns:
                df_5m = identify_fvg(df_5m)

            # ── HMM: train FIRST — posteriors needed for feature vectors ─────────
            # The HMM must be fitted before any x_arr_t is built because
            # hmm_prob_choppy/volatile/trending are part of FEATURE_NAMES.
            # _get_hmm_posteriors_for_bar() is called per candidate bar during
            # grid search and guardian_only path — it decodes a 50-bar window
            # ending at each bar_idx so regime context is historically accurate.
            # df_5m passed so HMM trains on cleaner 5m regime transitions;
            # falls back to df_1m automatically if 5m has < 500 bars.
            self._train_hmm(df_1m, df_5m)

            # ── AUTO-TUNER: find label params with best bull+bear diversity ────
            # Grid search and training both use the same 20-bar stride (~246
            # candidates from 5000 bars). MIN_LABELS_EACH=100 needs a ~10%
            # directional hit rate — easily achievable on any Volatility index.
            LABEL_WINDOW      = AutonomousStrategyAgent.LABEL_MAX_BARS
            STRIDE            = AutonomousStrategyAgent.TRAIN_STRIDE
            WARMUP            = 50
            candidate_indices = list(range(WARMUP, len(df_1m) - LABEL_WINDOW, STRIDE))

            if len(candidate_indices) < 30:
                print(f"[ASA] {self.symbol}: only {len(candidate_indices)} candidate bars — need at least 30. Staying inactive.")
                return
            MIN_LABELS_EACH = 100  # minimum bull AND bear labels per direction.
            # Must be high enough that after 80/20 split + purge_gap the holdout
            # still contains meaningful samples for validation.
            # Worst-case purge_gap = int(tuned_bars_max / STRIDE) + 1
            #   = int(90/5) + 1 = 19 at STRIDE=5, bars_max=90
            # holdout = (MIN_LABELS_EACH*2)*0.20 - 19 = 200*0.20 - 19 = 21 samples
            # 21 >> 5-signal gate → guaranteed meaningful validation every time.
            # With 972 candidates at STRIDE=5, a 10% hit rate yields 97 labels/direction
            # — easily achievable on any Volatility index.

            # ── GUARDIAN-ONLY FAST PATH ───────────────────────────────────────
            # Skip the grid search entirely — params are locked to existing values
            # so running the full grid would build a dataset with different params
            # than what the live system uses, creating a label mismatch.
            # Build the dataset directly with the existing tuned params, then jump
            # straight to Gaussian training.
            if guardian_only:
                tuned_mfe  = getattr(self, "_tuned_mfe",  AutonomousStrategyAgent.LABEL_MIN_MFE)
                tuned_mae  = getattr(self, "_tuned_mae",  AutonomousStrategyAgent.LABEL_MAX_MAE)
                tuned_bars = getattr(self, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS)
                print(
                    f"[ASA] {self.symbol}: guardian_only=True — skipping grid search, "                    f"using locked params MFE={tuned_mfe} MAE={tuned_mae} BARS={tuned_bars}"
                )
                X_go, y_go, idx_go = [], [], []
                for idx in candidate_indices:
                    feats = self._build_features(df_1m, df_5m, idx)
                    if feats is None:
                        continue
                    lbl = self._label_bar(
                        df_1m, idx,
                        min_mfe_atr=tuned_mfe,
                        max_mae_atr=tuned_mae,
                        max_bars=tuned_bars,
                    )
                    x_arr_t = np.array([feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
                    # Overwrite the last 3 slots with HMM posteriors for this bar.
                    # FEATURE_NAMES ends with [hmm_prob_choppy, hmm_prob_volatile,
                    # hmm_prob_trending] so [-3:] is always the correct slice.
                    hmm_indices = self._get_hmm_feature_indices()
                    x_arr_t[hmm_indices] = self._get_hmm_posteriors_for_bar(df_1m, idx, df_5m=df_5m)
                    if np.any(np.isnan(x_arr_t)) or np.any(np.isinf(x_arr_t)):
                        continue
                    X_go.append(x_arr_t)
                    y_go.append(lbl)
                    idx_go.append(idx)
                best_X   = np.array(X_go, dtype=float)
                best_y   = np.array(y_go, dtype=int)
                best_idx = idx_go
                n_bull_all = int(np.sum(best_y == 1))
                n_bear_all = int(np.sum(best_y == -1))
                if n_bull_all < MIN_LABELS_EACH or n_bear_all < MIN_LABELS_EACH:
                    print(
                        f"[ASA] {self.symbol}: guardian_only retrain skipped — "                        f"insufficient labels (bull={n_bull_all} bear={n_bear_all} need {MIN_LABELS_EACH} each). "                        f"Keeping existing Guardian."
                    )
                    return

            def _count_diversity(y):
                return int(np.sum(y == 1)), int(np.sum(y == -1))

            def _score_combo(nb, nr):
                """Higher = better. Rewards quantity and balance equally.
                Used as a fast pre-filter — model accuracy is evaluated
                separately in _probe_accuracy for qualifying combos."""
                total   = nb + nr
                balance = min(nb, nr) / max(nb, nr, 1)   # 1.0 = perfect balance
                return total * balance

            def _probe_accuracy(X_try, y_try, bars):
                """
                Train a lightweight GaussianNB probe on the directional labels
                from this combo and return its signal-only holdout accuracy.

                Used to rank label-param combos by PREDICTIVE POWER rather than
                just label quantity/balance. The combo where the model actually
                learns the most predictive signal wins — not the one that merely
                produces the most labels.

                Returns 0.0 if the holdout is too small to evaluate meaningfully.

                Parameters
                ----------
                X_try  : np.ndarray of feature vectors for all candidates in combo
                y_try  : np.ndarray of labels (1, -1, 0) for all candidates
                bars   : tuned_bars for this combo — used to compute purge gap
                """
                from sklearn.naive_bayes import GaussianNB

                # Filter to directional labels only (same as main training path)
                dir_mask = y_try != 0
                Xd = X_try[dir_mask]
                yd = y_try[dir_mask]

                if len(Xd) < 20:
                    return 0.0

                # Walk-forward split with purge gap — mirrors main training split
                # exactly so accuracy is comparable across combos.
                sp        = int(len(Xd) * 0.80)
                pg        = int(bars / STRIDE) + 1
                X_tr      = Xd[:sp]
                y_tr      = yd[:sp]
                X_ho      = Xd[sp + pg:]
                y_ho      = yd[sp + pg:]

                if len(X_ho) < 5:
                    return 0.0

                # Fit normaliser on train split only — no leakage
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                X_tr_n = scaler.fit_transform(X_tr)
                X_ho_n = scaler.transform(X_ho)

                # Train probe GaussianNB
                try:
                    probe = GaussianNB(var_smoothing=1e-5)
                    probe.fit(X_tr_n, y_tr)
                except Exception:
                    return 0.0

                # Signal-only accuracy: only evaluate on bars with a real label
                signal_mask  = y_ho != 0
                n_signals    = int(signal_mask.sum())
                if n_signals < 5:
                    return 0.0

                preds    = probe.predict(X_ho_n[signal_mask])
                labels   = y_ho[signal_mask]
                return float(np.mean(preds == labels))

            # Always run the full grid — even if defaults already pass MIN_LABELS_EACH
            # — so we always pick the globally best params, not just the first ones.
            bounds = AutonomousStrategyAgent.SYMBOL_LABEL_BOUNDS.get(
                self.symbol, None
            )
            if bounds is None:
                print(
                    f"[ASA] ⚠️  {self.symbol}: not in SYMBOL_LABEL_BOUNDS — "
                    f"using DEFAULT_LABEL_BOUNDS {AutonomousStrategyAgent.DEFAULT_LABEL_BOUNDS}. "
                    f"Consider adding this symbol for tuned label parameters."
                )
                bounds = AutonomousStrategyAgent.DEFAULT_LABEL_BOUNDS
            mfe_min, mfe_max, mae_min, mae_max, bars_min, bars_max = bounds

            mfe_steps  = np.round(np.linspace(mfe_min,  mfe_max,  5), 2)
            mae_steps  = np.round(np.linspace(mae_min,  mae_max,  5), 2)
            bars_steps = list(map(int, np.linspace(bars_min, bars_max, 4)))

            if not guardian_only:
                best_score    = -1.0
                best_X        = None
                best_y        = None
                best_idx      = []
                tuned_mfe     = AutonomousStrategyAgent.LABEL_MIN_MFE
                tuned_mae     = AutonomousStrategyAgent.LABEL_MAX_MAE
                tuned_bars    = AutonomousStrategyAgent.LABEL_MAX_BARS
                n_bull_all    = 0
                n_bear_all    = 0

                print(f"[ASA] {self.symbol}: running full label-param grid search ({len(mfe_steps)}×{len(mae_steps)}×{len(bars_steps)} combos)...")
                _total_combos = len(mfe_steps) * len(mae_steps) * len(bars_steps)
                send_notification(
                    f"🔍 [ASA] {self.symbol} — Grid Search Started\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔢 Combos        : {_total_combos} ({len(mfe_steps)}×{len(mae_steps)}×{len(bars_steps)})\n"
                    f"📊 1m Bars       : {len(df_1m)}\n"
                    f"📋 Candidates    : {len(candidate_indices)}\n"
                    f"⏱️  Time          : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC\n"
                    f"Result will follow shortly."
                )

                # ── FEATURE CACHE ─────────────────────────────────────────────
                # _build_features does not depend on (mfe, mae, bars) — its output
                # is identical for every grid combo at a given index. Pre-compute
                # all feature vectors once and reuse them across the grid, reducing
                # feature computation from O(combos × candidates) to O(candidates).
                _feat_cache: dict = {}   # idx → x_arr_t (pre-built, NaN-filtered)
                _hmm_indices = self._get_hmm_feature_indices()
                for _idx in candidate_indices:
                    _feats = self._build_features(df_1m, df_5m, _idx)
                    if _feats is None:
                        continue
                    _x = np.array([_feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
                    _x[_hmm_indices] = self._get_hmm_posteriors_for_bar(df_1m, _idx, df_5m=df_5m)
                    if np.any(np.isnan(_x)) or np.any(np.isinf(_x)):
                        continue
                    _feat_cache[_idx] = _x

                for bars in bars_steps:
                    for mfe in mfe_steps:
                        for mae in mae_steps:
                            if mae >= mfe or mfe < mae * 2.5:   # reject: MFE must be >= 2.5× MAE (e.g. MFE=1.0 requires MAE <= 0.40)
                                continue
                            X_try, y_try, idx_try = [], [], []
                            for idx in candidate_indices:
                                if idx not in _feat_cache:
                                    continue
                                x_arr_t = _feat_cache[idx]
                                lbl = self._label_bar(
                                    df_1m, idx,
                                    min_mfe_atr=float(mfe),
                                    max_mae_atr=float(mae),
                                    max_bars=int(bars),
                                )
                                X_try.append(x_arr_t)
                                y_try.append(lbl)
                                idx_try.append(idx)

                            nb, nr = _count_diversity(np.array(y_try))
                            if nb >= MIN_LABELS_EACH and nr >= MIN_LABELS_EACH:
                                # ── TWO-STAGE SELECTION ───────────────────────
                                # Stage 1 (gate): quantity + balance must meet
                                # minimum threshold — already checked above.
                                # Stage 2 (rank): among qualifying combos, pick
                                # the one where a GaussianNB probe achieves the
                                # highest signal-only holdout accuracy. This
                                # selects label params that produce the most
                                # PREDICTIVE training signal, not just the most
                                # numerous or balanced labels.
                                X_try_arr = np.array(X_try, dtype=float)
                                y_try_arr = np.array(y_try, dtype=int)
                                acc = _probe_accuracy(X_try_arr, y_try_arr, int(bars))
                                if acc > best_score:
                                    best_score = acc
                                    best_X     = X_try_arr
                                    best_y     = y_try_arr
                                    best_idx   = list(idx_try)
                                    tuned_mfe  = float(mfe)
                                    tuned_mae  = float(mae)
                                    tuned_bars = int(bars)
                                    n_bull_all = nb
                                    n_bear_all = nr

                if best_X is None:
                    # ── DIAGNOSTIC: understand WHY the tuner failed ───────────────
                    # Run one pass with the widest possible params and count what
                    # the labeller actually produces to identify the bottleneck.
                    diag_mfe  = float(mfe_steps[0])
                    diag_mae  = float(mae_steps[-1])
                    diag_bars = int(bars_steps[-1])
                    diag_bull = diag_bear = diag_zero = diag_feat_none = diag_atr_zero = diag_nan = 0
                    atr_values = []
                    for idx in candidate_indices:
                        feats = self._build_features(df_1m, df_5m, idx)
                        if feats is None:
                            diag_feat_none += 1
                            continue
                        atr_val = float(df_1m["ATR"].iloc[idx]) if "ATR" in df_1m.columns else 0.0
                        if atr_val <= 0 or np.isnan(atr_val):
                            diag_atr_zero += 1
                            continue
                        atr_values.append(atr_val)
                        x_check = np.array([feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
                        if np.any(np.isnan(x_check)) or np.any(np.isinf(x_check)):
                            diag_nan += 1
                            continue
                        lbl = self._label_bar(df_1m, idx,
                            min_mfe_atr=diag_mfe, max_mae_atr=diag_mae, max_bars=diag_bars)
                        if lbl == 1:    diag_bull += 1
                        elif lbl == -1: diag_bear += 1
                        else:           diag_zero += 1

                    total_usable   = diag_bull + diag_bear + diag_zero
                    atr_med        = float(np.median(atr_values)) if atr_values else 0.0
                    atr_mean       = float(np.mean(atr_values))   if atr_values else 0.0
                    close_val      = float(df_1m["close"].iloc[-1]) if len(df_1m) else 0.0
                    atr_pct_price  = (atr_med / close_val * 100)   if close_val > 0 else 0.0

                    diag_msg = (
                        f"⚠️ [ASA] {self.symbol} — Auto-Tuner Exhausted\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"❌ No combo found with ≥{MIN_LABELS_EACH} bull AND bear labels.\n"
                        f"\n📊 DIAGNOSTICS (widest params: MFE={diag_mfe} MAE={diag_mae} BARS={diag_bars})\n"
                        f"  Candidates     : {len(candidate_indices)}\n"
                        f"  Features=None  : {diag_feat_none}\n"
                        f"  ATR=0/NaN      : {diag_atr_zero}\n"
                        f"  NaN features   : {diag_nan}\n"
                        f"  Usable bars    : {total_usable}\n"
                        f"  Bull labels    : {diag_bull} ({diag_bull/max(total_usable,1)*100:.1f}%)\n"
                        f"  Bear labels    : {diag_bear} ({diag_bear/max(total_usable,1)*100:.1f}%)\n"
                        f"  Zero labels    : {diag_zero} ({diag_zero/max(total_usable,1)*100:.1f}%)\n"
                        f"\n📈 ATR stats\n"
                        f"  Median ATR     : {atr_med:.5f}\n"
                        f"  ATR % of price : {atr_pct_price:.4f}%\n"
                        f"  Last close     : {close_val:.5f}\n"
                        f"  MFE target     : {atr_med * diag_mfe:.5f} ({diag_mfe:.1f}× ATR)\n"
                        f"\n⏳ Will retry after 100 new 1m bars (~1.5 hrs)."
                    )
                    print(f"[ASA DIAG] {self.symbol}:\n{diag_msg}")
                    self._retrain_df_1m = df_1m
                    self._retrain_df_5m = df_5m
                    self._failed_train_bar_count = len(df_1m)
                    send_notification(diag_msg)
                    return

            # Store tuned params on instance so they persist to DB.
            # guardian_only=True: preserve existing tuned params — the students and
            # _suggested_sl (stop loss) depend on these values. Silently switching
            # label criteria mid-session would mislabel partial_fit updates and
            # change the stop distance on live trades without any signal.
            # The Guardian is trained on whatever params the grid finds, but the
            # live system keeps the params it was originally calibrated against.
            if not guardian_only:
                self._tuned_mfe  = tuned_mfe
                self._tuned_mae  = tuned_mae
                self._tuned_bars = tuned_bars
                # Compute median ATR from the winning training bar indices (best_idx).
                # atr_values only exists in the failure diagnostic block — use best_idx
                # which is always populated on the success path.
                if best_idx and "ATR" in df_1m.columns:
                    _train_atrs = [
                        float(df_1m["ATR"].iloc[i])
                        for i in best_idx
                        if 0 <= i < len(df_1m) and float(df_1m["ATR"].iloc[i]) > 0
                    ]
                    if _train_atrs:
                        self._train_atr_median = float(np.median(_train_atrs))
            else:
                # Use the existing tuned params for Guardian training too, so
                # the new Guardian is evaluated on the same label definition
                # as the students — apples-to-apples comparison in revalidation.
                tuned_mfe  = getattr(self, "_tuned_mfe",  tuned_mfe)
                tuned_mae  = getattr(self, "_tuned_mae",  tuned_mae)
                tuned_bars = getattr(self, "_tuned_bars", tuned_bars)

            if not guardian_only:
                print(
                    f"[ASA] {self.symbol}: best label params → "
                    f"MFE={tuned_mfe} MAE={tuned_mae} BARS={tuned_bars} "
                    f"(bull={n_bull_all} bear={n_bear_all} probe_acc={best_score:.3f})"
                )
                send_notification(
                    f"⚙️ [ASA] {self.symbol} — Label Params Auto-Tuned\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔧 MFE          : {tuned_mfe} ATR\n"
                    f"🔧 MAE          : {tuned_mae} ATR\n"
                    f"🔧 BARS         : {tuned_bars}\n"
                    f"📈 Bull Labels  : {n_bull_all}\n"
                    f"📉 Bear Labels  : {n_bear_all}\n"
                    f"🧠 Probe Acc    : {best_score:.1%} (GaussianNB signal-only holdout)\n"
                    f"  Selected as most predictive combo across grid\n"
                    f"⏱️  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC"
                )
            else:
                print(
                    f"[ASA] {self.symbol}: guardian_only retrain — "
                    f"using locked params MFE={tuned_mfe} MAE={tuned_mae} BARS={tuned_bars} "
                    f"(bull={n_bull_all} bear={n_bear_all})"
                )

            # best_X / best_y / best_idx are the winning grid combo data —
            # use them directly as the training set (no separate resample needed
            # since the grid already ran at the fine stride).
            X_arr   = best_X
            y_arr   = best_y
            idx_arr = np.array(best_idx, dtype=int)

            # ── FILTER: keep only directional labels (drop 0 — no-setup bars) ─
            # Training on class 0 causes the classifier to learn "do nothing" as
            # the dominant strategy due to class imbalance. The confidence threshold
            # already acts as the hold filter — the model only needs to distinguish
            # bull from bear on bars where a real move actually occurred.
            directional_mask = y_arr != 0
            X_arr   = X_arr[directional_mask]
            y_arr   = y_arr[directional_mask]
            idx_arr = idx_arr[directional_mask]   # keep aligned — same rows removed

            valid = len(X_arr)   # count of directional (non-neutral) labels used for training

            if valid < 20:
                print(f"[ASA] {self.symbol}: too few directional labels ({valid}) — staying inactive")
                return

            # ── WALK-FORWARD SPLIT: train on first 80%, validate on last 20% ─
            # Normaliser is fitted ONLY on the training split so the holdout
            # is truly unseen — fitting on the full set would leak future
            # distribution info into the normaliser.
            #
            # PURGE GAP: each label looks forward up to tuned_bars into the future.
            # Without a gap, the last training samples share the same future price
            # action as the first holdout samples — data leakage that makes holdout
            # accuracy falsely optimistic. We skip purge_gap samples after split_idx
            # so train and holdout share zero forward-looking price action.
            split_idx  = int(len(X_arr) * 0.80)
            purge_gap  = int(tuned_bars / STRIDE) + 1   # stride steps to skip

            X_train    = X_arr[:split_idx]
            y_train    = y_arr[:split_idx]
            idx_train  = idx_arr[:split_idx]

            X_holdout  = X_arr[split_idx + purge_gap:]
            y_holdout  = y_arr[split_idx + purge_gap:]

            if len(X_train) < 20:
                print(f"[ASA] {self.symbol}: training split too small ({len(X_train)}) — staying inactive")
                return

            n_bull = int(np.sum(y_train == 1))
            n_bear = int(np.sum(y_train == -1))
            if n_bull == 0 or n_bear == 0:
                # Should not happen after auto-tuner, but guard defensively
                print(f"[ASA] {self.symbol}: no diversity after filter (bull={n_bull} bear={n_bear}) — staying inactive")
                return

            # Fit normaliser on training data only
            train_normalizer = WelfordNormalizer(len(self.FEATURE_NAMES))
            for x in X_train:
                train_normalizer.update(x)

            # Snap the slow EMA mean to the exact arithmetic mean of the batch.
            # With alpha=0.002, _ema_mean only reaches ~50% of the true mean after
            # 350 observations — with 200-500 training samples it stays significantly
            # off-center. normalize() uses _ema_mean for centering, so un-snapped
            # features would be shifted, causing the Guardian to learn a biased
            # distribution and the live Students to "chase" the center for weeks.
            # At training time there is no drift yet so the arithmetic mean IS the
            # correct center. The EMA will naturally diverge from it as live data
            # flows in, which is the intended long-term behaviour.
            train_normalizer._ema_mean = train_normalizer.mean.copy()

            X_train_norm   = np.vstack([train_normalizer.normalize(x) for x in X_train])
            X_holdout_norm = np.vstack([train_normalizer.normalize(x) for x in X_holdout]) \
                             if len(X_holdout) > 0 else None

            # ── BATCH TRAIN: use GaussianNB for better accuracy on small datasets ──
            # SGD (linear) cannot learn feature interactions (e.g. RSI+ADX+momentum
            # together) and needs thousands of samples to converge. GaussianNB is
            # probabilistic, handles small datasets well, and gives calibrated
            # probabilities out of the box — perfect for holdout threshold tuning.
            # SGD is retained on self.clf for live partial_fit updates only.
            from sklearn.naive_bayes import GaussianNB
            batch_clf = GaussianNB(var_smoothing=1e-5)  # 1e-5 (sklearn default) — more decisive, sharper probability separation
            batch_clf.fit(X_train_norm, y_train)

            if not guardian_only:
                # Full cold-start / degradation path — warmup students from batch
                # data so live updates build on top of historical knowledge.
                # Compute balanced sample weights for both Students.
                # class_weight="balanced" is not supported with partial_fit.
                cw = compute_class_weight('balanced', classes=self._CLASSES, y=y_train)
                self._clf_sample_weights = {-1: float(cw[0]), 1: float(cw[1])}
                self._pac_sample_weights = {-1: float(cw[0]), 1: float(cw[1])}
                clf_sw = np.array([self._clf_sample_weights[lbl] for lbl in y_train])
                pac_sw = np.array([self._pac_sample_weights[lbl] for lbl in y_train])
                self.clf.partial_fit(X_train_norm, y_train, classes=self._CLASSES, sample_weight=clf_sw)
                self.pac.partial_fit(X_train_norm, y_train, classes=self._CLASSES, sample_weight=pac_sw)
                self._pac_ready = True
            else:
                # Daily Guardian-only retrain — students are left completely
                # untouched. Their live adaptation and normalizer state are
                # preserved. Only the Guardian (GaussianNB) gets a fresh fit.
                print(f"[ASA] {self.symbol}: guardian_only=True — students and normalizer preserved.")

            # ── HOLDOUT VALIDATION ───────────────────────────────────────────
            # Reject the model if it cannot beat a naive majority-class baseline
            # on truly unseen data. This is the final over-fit gate.
            if X_holdout_norm is not None and len(X_holdout_norm) >= 5:
                # ── SIGNAL-ONLY VALIDATION ───────────────────────────────────
                # The label distribution is heavily skewed toward 0 (no trade) because
                # the dual-TF trend filter is strict. A brainless model that always
                # predicts "no trade" would score 85-90% accuracy — making accuracy
                # a useless gate. Instead we only evaluate on bars that actually had
                # a real setup (label = 1 or -1). On those bars a random coin-flip
                # between bull and bear would be right 50% of the time. The ASA must
                # beat HOLDOUT_MIN_ACCURACY on real setups to prove it has learned genuine directional bias.
                holdout_preds = batch_clf.predict(X_holdout_norm)
                signal_mask = y_holdout != 0
                n_signals   = int(signal_mask.sum())

                if n_signals >= 5:
                    signal_preds    = holdout_preds[signal_mask]
                    signal_labels   = y_holdout[signal_mask]
                    holdout_accuracy  = float(np.mean(signal_preds == signal_labels))
                    baseline_accuracy = AutonomousStrategyAgent.HOLDOUT_MIN_ACCURACY

                    print(
                        f"[ASA] {self.symbol}: signal-only holdout accuracy={holdout_accuracy:.3f} "
                        f"vs required baseline={baseline_accuracy:.3f} | "
                        f"n_signals={n_signals} (bull={int((signal_labels==1).sum())} "
                        f"bear={int((signal_labels==-1).sum())}) | "
                        f"train={len(X_train)} holdout={len(X_holdout)}"
                    )

                    if holdout_accuracy < baseline_accuracy:
                        if guardian_only:
                            # Hourly retrain — existing Guardian kept, students unaffected.
                            # Do NOT touch _failed_train_bar_count or model_ready —
                            # those belong to the cold-start retry path.
                            self._last_hourly_retrain_passed = False  # signal failure to scheduler
                            print(
                                f"[ASA] ⚠️  {self.symbol}: hourly Guardian retrain failed holdout "
                                f"(acc={holdout_accuracy:.1%}) — keeping existing Guardian."
                            )
                            send_notification(
                                f"⚠️ [ASA] {self.symbol} — Hourly Guardian Retrain FAILED holdout\n"
                                f"acc={holdout_accuracy:.1%} vs required={baseline_accuracy:.0%} — existing Guardian retained."
                            )
                            return
                        print(
                            f"[ASA] ⚠️  {self.symbol}: model does NOT beat random-direction baseline "
                            f"on real setups — staying inactive."
                        )
                        self._retrain_df_1m = df_1m
                        self._retrain_df_5m = df_5m
                        self._failed_train_bar_count = len(df_1m)
                        send_notification(
                            f"⚠️ [ASA] {self.symbol} — Holdout Validation FAILED\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"🎯 Signal Accuracy : {holdout_accuracy:.1%} (on {n_signals} real setups)\n"
                            f"📏 Required        : {baseline_accuracy:.0%} (HOLDOUT_MIN_ACCURACY)\n"
                            f"📊 Train Bars      : {len(X_train)} | Holdout: {len(X_holdout)}\n"
                            f"❌ Model did not meet accuracy gate — staying inactive.\n"
                            f"⏳ Will retry automatically after 100 new 1m bars (~1.5 hrs)."
                        )
                        return   # do NOT set model_ready
                else:
                    # Too few real signals in holdout to validate meaningfully —
                    # allow the model through rather than blocking on noise.
                    holdout_accuracy  = None
                    baseline_accuracy = None
                    print(
                        f"[ASA] {self.symbol}: only {n_signals} real signals in holdout "
                        f"(need 5) — skipping signal-only validation, activating model."
                    )

            # ── ACTIVATE: model passed validation ────────────────────────────
            # batch_clf and train_normalizer are local variables here.
            # They are written to self inside the _model_lock below so
            # get_signal never observes a half-swapped state.
            # Do NOT write self._batch_clf or self._batch_normalizer here —
            # those early writes would race with get_signal before the lock is acquired.

            # ── EXTRA TREES + ISOTONIC CALIBRATION (full retrain only) ─────
            # Skipped on guardian_only path — ET is not retrained there and
            # the existing ET (already validated) continues unchanged in the
            # atomic swap. Both accuracy gates only apply on full retrain.
            #
            # DUAL ACCURACY GATE: both GaussianNB AND ExtraTrees must independently
            # clear HOLDOUT_MIN_ACCURACY (70%). If either fails, the ENTIRE training
            # is rejected — no fallback, no partial activation, no Guardian-only mode.
            # One weak model cannot free-ride on the other's gate.
            _new_extra_trees = None  # safe default — set below on full retrain only
            _et_acc          = None  # safe default — set below on full retrain only
            if not guardian_only or quality_only:
                try:
                    et_base = ExtraTreesClassifier(
                        n_estimators     = 200,
                        max_depth        = 6,       # 8 → 6: ~217 train samples — depth 8 risks memorising, 6 matches quality clf
                        max_features     = "sqrt",
                        min_samples_leaf = 5,
                        class_weight     = "balanced_subsample",
                        random_state     = 42,
                        n_jobs           = 1,
                    )
                    # Wrap in isotonic calibration — maps raw vote fractions to
                    # empirical probabilities so ensemble averaging is meaningful.
                    # Use TimeSeriesSplit to prevent look-ahead bias in financial time-series.
                    tscv = TimeSeriesSplit(n_splits=3)
                    et = CalibratedClassifierCV(
                        estimator = et_base,
                        method    = "isotonic",
                        cv        = tscv,
                    )
                    et.fit(X_train_norm, y_train)

                    # ── FEATURE IMPORTANCE + HMM HEALTH CHECK ────────────────
                    # After every retrain:
                    #   1. Log top-10 features to Telegram.
                    #   2. Measure combined avg importance of the 3 HMM posteriors.
                    #   3. If below HMM_IMPORTANCE_THRESHOLD → force HMM retrain (A).
                    #   4. If still below after retrain → neutralise posteriors (B).
                    try:
                        def _get_importances(cal_est):
                            if hasattr(cal_est, "estimator"):
                                return cal_est.estimator.feature_importances_
                            elif hasattr(cal_est, "feature_importances_"):
                                return cal_est.feature_importances_
                            return None

                        imp_arrays = [
                            _get_importances(ce)
                            for ce in et.calibrated_classifiers_
                            if _get_importances(ce) is not None
                        ]
                        if not imp_arrays:
                            raise ValueError("Could not extract feature importances from any fold")
                        importances = np.mean(imp_arrays, axis=0)

                        top_n   = 10
                        top_idx = np.argsort(importances)[::-1][:top_n]
                        imp_lines = "\n".join(
                            f"  {self.FEATURE_NAMES[i]:35s}: {importances[i]:.4f}"
                            for i in top_idx
                        )
                        imp_msg = (
                            f"🌲 [{self.symbol}] ExtraTrees Top-{top_n} Features\n"
                            f"{imp_lines}"
                        )
                        print(imp_msg)
                        send_notification(imp_msg)

                        hmm_feat_names = ["hmm_prob_choppy", "hmm_prob_volatile", "hmm_prob_trending"]
                        hmm_indices    = [
                            self.FEATURE_NAMES.index(f)
                            for f in hmm_feat_names
                            if f in self.FEATURE_NAMES
                        ]
                        if hmm_indices:
                            hmm_avg_imp = float(np.mean(importances[hmm_indices]))
                            self._hmm_importance = hmm_avg_imp
                            threshold = self.HMM_IMPORTANCE_THRESHOLD

                            if hmm_avg_imp < threshold:
                                send_notification(
                                    f"⚠️ [{self.symbol}] HMM regime features are stale\n"
                                    f"Avg importance: {hmm_avg_imp:.4f} (threshold: {threshold})\n"
                                    f"Triggering forced HMM retrain..."
                                )
                                retrain_ok = self._train_hmm(df_1m, df_5m)
                                if retrain_ok:
                                    self._hmm_degraded = False
                                    send_notification(
                                        f"✅ [{self.symbol}] HMM retrained successfully.\n"
                                        f"Fresh posteriors will feed into live updates immediately.\n"
                                        f"Importance will be re-evaluated on next 2h retrain."
                                    )
                                else:
                                    self._hmm_degraded   = True
                                    self._hmm_posteriors = np.array([1/3, 1/3, 1/3], dtype=float)
                                    send_notification(
                                        f"🔴 [{self.symbol}] HMM retrain failed — posteriors neutralised.\n"
                                        f"Regime context set to uniform [0.333, 0.333, 0.333].\n"
                                        f"Guardian and ExtraTrees will operate without regime bias\n"
                                        f"until the next 2h retrain recovers the HMM."
                                    )
                            else:
                                if self._hmm_degraded:
                                    self._hmm_degraded = False
                                    send_notification(
                                        f"✅ [{self.symbol}] HMM regime features recovered.\n"
                                        f"Avg importance: {hmm_avg_imp:.4f} — posteriors restored."
                                    )

                    except Exception as _fi_err:
                        tb = traceback.format_exc()
                        print(f"[ASA] {self.symbol}: feature importance / HMM health check failed — {_fi_err}\n{tb}")

                    # ── ET HOLDOUT ACCURACY GATE ──────────────────────────────
                    # ET must independently clear HOLDOUT_MIN_ACCURACY (70%).
                    # If ET fails: ENTIRE training rejected — same as GNB failing.
                    # No Guardian-only fallback. Both must pass or bot stays inactive.
                    if X_holdout_norm is not None and len(X_holdout_norm) >= 5:
                        try:
                            et_ho_preds  = et.predict(X_holdout_norm)
                            et_sig_mask  = y_holdout != 0
                            et_n_signals = int(et_sig_mask.sum())
                            if et_n_signals >= 5:
                                _et_acc      = float(np.mean(
                                    et_ho_preds[et_sig_mask] == y_holdout[et_sig_mask]
                                ))
                                _et_required = AutonomousStrategyAgent.HOLDOUT_MIN_ACCURACY
                                if _et_acc < _et_required:
                                    if guardian_only:
                                        # Hourly retrain — ET failed gate.
                                        # Keep existing ET and quality classifiers untouched.
                                        # Do NOT poison _failed_train_bar_count — that belongs
                                        # to the cold-start retry path, not the hourly refresh.
                                        self._last_hourly_retrain_passed = False  # signal failure to scheduler
                                        print(
                                            f"[ASA] {self.symbol}: hourly ET retrain FAILED holdout gate "
                                            f"(acc={_et_acc:.1%} ≤ required={_et_required:.0%}) — "
                                            f"keeping existing ET and quality classifiers."
                                        )
                                        send_notification(
                                            f"⚠️ [ASA] {self.symbol} — Hourly ET retrain FAILED\n"
                                            f"acc={_et_acc:.1%} ≤ {_et_required:.0%} required\n"
                                            f"Existing ET and quality classifiers retained.\n"
                                            f"GaussianNB still refreshed. Will retry next hour."
                                        )
                                        return
                                    print(
                                        f"[ASA] {self.symbol}: ExtraTrees FAILED holdout gate "
                                        f"(acc={_et_acc:.1%} ≤ required={_et_required:.0%}) — "
                                        f"entire training rejected."
                                    )
                                    send_notification(
                                        f"⚠️ [ASA] {self.symbol} — Dual model gate FAILED\n"
                                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                                        f"ExtraTrees acc={_et_acc:.1%} ≤ {_et_required:.0%} required\n"
                                        f"GNB passed but ET failed — BOTH rejected.\n"
                                        f"Both models must clear {_et_required:.0%} to go live.\n"
                                        f"⏳ Will retry after 100 new 1m bars."
                                    )
                                    self._retrain_df_1m          = df_1m
                                    self._retrain_df_5m          = df_5m
                                    self._failed_train_bar_count = len(df_1m)
                                    return   # do NOT set model_ready
                                else:
                                    print(
                                        f"[ASA] {self.symbol}: ExtraTrees passed holdout gate "
                                        f"(acc={_et_acc:.1%} on {et_n_signals} real setups)"
                                    )
                        except Exception as _et_gate_err:
                            print(f"[ASA] {self.symbol}: ET accuracy gate error — {_et_gate_err}")

                    _new_extra_trees = et
                    print(
                        f"[ASA] {self.symbol}: ExtraTrees+Isotonic trained — "
                        f"200 trees | depth=8 | cv=3 | {len(X_train_norm)} samples"
                        + (f" | acc={_et_acc:.1%}" if _et_acc is not None else "")
                    )

                except Exception as _et_err:
                    tb = traceback.format_exc()
                    print(f"[ASA] {self.symbol}: ExtraTrees training failed — {_et_err}\n{tb}")
                    if guardian_only:
                        # Hourly retrain crash — keep existing ET and quality classifiers.
                        # Do NOT poison _failed_train_bar_count.
                        self._last_hourly_retrain_passed = False  # signal failure to scheduler
                        send_notification(
                            f"⚠️ [ASA] {self.symbol} — Hourly ET retrain CRASHED\n"
                            f"{type(_et_err).__name__}: {str(_et_err)[:200]}\n"
                            f"Existing ET and quality classifiers retained. Will retry next hour."
                        )
                        return
                    send_notification(
                        f"⚠️ [ASA] {self.symbol} — ExtraTrees training failed\n"
                        f"Both models required — entire training REJECTED.\n"
                        f"{type(_et_err).__name__}: {str(_et_err)[:200]}\n"
                        f"Traceback: {tb.strip().splitlines()[-1]}"
                    )
                    self._retrain_df_1m          = df_1m
                    self._retrain_df_5m          = df_5m
                    self._failed_train_bar_count = len(df_1m)
                    return   # do NOT set model_ready

            # ── SVM + ISOTONIC CALIBRATION (full retrain only) ──────────────
            # SVM with RBF kernel finds the maximum-margin decision boundary.
            # Calibrated with isotonic regression so predict_proba is meaningful.
            # All three models (GNB, ET, SVM) must agree on direction — no signal
            # fires unless all three vote the same way.
            _new_svm  = None   # safe default
            _svm_acc  = None
            if not guardian_only or quality_only:
                try:
                    svm_base = SVC(
                        kernel       = "rbf",
                        C            = 1.0,
                        gamma        = "scale",
                        class_weight = "balanced",
                        probability  = False,
                        random_state = 42,
                    )
                    tscv_svm = TimeSeriesSplit(n_splits=3)
                    svm_cal  = CalibratedClassifierCV(
                        estimator = svm_base,
                        method    = "isotonic",
                        cv        = tscv_svm,
                    )
                    svm_cal.fit(X_train_norm, y_train)

                    # ── SVM HOLDOUT ACCURACY GATE ─────────────────────────────
                    if X_holdout_norm is not None and len(X_holdout_norm) >= 5:
                        try:
                            svm_ho_preds  = svm_cal.predict(X_holdout_norm)
                            svm_sig_mask  = y_holdout != 0
                            svm_n_signals = int(svm_sig_mask.sum())
                            if svm_n_signals >= 5:
                                _svm_acc     = float(np.mean(
                                    svm_ho_preds[svm_sig_mask] == y_holdout[svm_sig_mask]
                                ))
                                _svm_required = AutonomousStrategyAgent.HOLDOUT_MIN_ACCURACY
                                if _svm_acc < _svm_required:
                                    if guardian_only:
                                        self._last_hourly_retrain_passed = False
                                        print(
                                            f"[ASA] {self.symbol}: hourly SVM retrain FAILED holdout gate "
                                            f"(acc={_svm_acc:.1%} < required={_svm_required:.0%}) — "
                                            f"keeping existing SVM."
                                        )
                                        send_notification(
                                            f"\u26a0\ufe0f [ASA] {self.symbol} \u2014 Hourly SVM retrain FAILED\n"
                                            f"acc={_svm_acc:.1%} < {_svm_required:.0%} required\n"
                                            f"Existing SVM retained. Will retry next hour."
                                        )
                                        return
                                    print(
                                        f"[ASA] {self.symbol}: SVM FAILED holdout gate "
                                        f"(acc={_svm_acc:.1%} < required={_svm_required:.0%}) — "
                                        f"entire training rejected."
                                    )
                                    send_notification(
                                        f"⚠️ [ASA] {self.symbol} — Quad model gate FAILED (SVM)\n"
                                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                                        f"SVM acc={_svm_acc:.1%} < {_svm_required:.0%} required\n"
                                        f"GNB+ET passed but SVM failed — ALL FOUR rejected.\n"
                                        f"All models must clear {_svm_required:.0%} to go live.\n"
                                        f"⏳ Will retry after 100 new 1m bars."
                                    )
                                    self._retrain_df_1m          = df_1m
                                    self._retrain_df_5m          = df_5m
                                    self._failed_train_bar_count = len(df_1m)
                                    return
                                else:
                                    print(
                                        f"[ASA] {self.symbol}: SVM passed holdout gate "
                                        f"(acc={_svm_acc:.1%} on {svm_n_signals} real setups)"
                                    )
                        except Exception as _svm_gate_err:
                            print(f"[ASA] {self.symbol}: SVM accuracy gate error \u2014 {_svm_gate_err}")

                    _new_svm = svm_cal
                    print(
                        f"[ASA] {self.symbol}: SVM+Isotonic trained \u2014 "
                        f"RBF kernel | C=1.0 | gamma=scale | cv=3 | {len(X_train_norm)} samples"
                        + (f" | acc={_svm_acc:.1%}" if _svm_acc is not None else "")
                    )

                except Exception as _svm_err:
                    tb = traceback.format_exc()
                    print(f"[ASA] {self.symbol}: SVM training failed \u2014 {_svm_err}\n{tb}")
                    if guardian_only:
                        self._last_hourly_retrain_passed = False
                        send_notification(
                            f"\u26a0\ufe0f [ASA] {self.symbol} \u2014 Hourly SVM retrain CRASHED\n"
                            f"{type(_svm_err).__name__}: {str(_svm_err)[:200]}\n"
                            f"Existing SVM retained. Will retry next hour."
                        )
                        return
                    send_notification(
                        f"\u26a0\ufe0f [ASA] {self.symbol} \u2014 SVM training failed\n"
                        f"All four models required — entire training REJECTED.\n"
                        f"{type(_svm_err).__name__}: {str(_svm_err)[:200]}\n"
                        f"Traceback: {tb.strip().splitlines()[-1]}"
                    )
                    self._retrain_df_1m          = df_1m
                    self._retrain_df_5m          = df_5m
                    self._failed_train_bar_count = len(df_1m)
                    return

            # ── LOGISTIC REGRESSION + L2 (full retrain only) ─────────────────
            # LR finds a linear decision boundary optimised on log-loss.
            # Orthogonal to ET (non-linear trees), SVM (margin boundary), and
            # GNB (naïve probability) — all 37 features contribute simultaneously
            # so no feature is silently ignored the way ET can ignore weak ones.
            # L2 penalty shrinks non-predictive weights toward zero, stabilising
            # the boundary at ~250 samples where the dataset is slightly under the
            # ~370-sample ideal (10× feature count) for 37 features.
            # max_iter=1000 ensures convergence on normalised data.
            _new_lr   = None
            _lr_acc   = None
            if not guardian_only or quality_only:
                try:
                    lr_base = LogisticRegression(
                        penalty      = "l2",
                        C            = 1.0,       # inverse regularisation strength — 1.0 matches SVM default
                        solver       = "lbfgs",   # best convergence on small normalised datasets
                        max_iter     = 1000,
                        class_weight = "balanced",
                        random_state = 42,
                    )
                    tscv_lr = TimeSeriesSplit(n_splits=3)
                    lr_cal  = CalibratedClassifierCV(
                        estimator = lr_base,
                        method    = "isotonic",
                        cv        = tscv_lr,
                    )
                    lr_cal.fit(X_train_norm, y_train)

                    # ── LR HOLDOUT ACCURACY GATE ──────────────────────────────
                    if X_holdout_norm is not None and len(X_holdout_norm) >= 5:
                        try:
                            lr_ho_preds  = lr_cal.predict(X_holdout_norm)
                            lr_sig_mask  = y_holdout != 0
                            lr_n_signals = int(lr_sig_mask.sum())
                            if lr_n_signals >= 5:
                                _lr_acc      = float(np.mean(
                                    lr_ho_preds[lr_sig_mask] == y_holdout[lr_sig_mask]
                                ))
                                _lr_required = AutonomousStrategyAgent.HOLDOUT_MIN_ACCURACY
                                if _lr_acc < _lr_required:
                                    print(
                                        f"[ASA] {self.symbol}: LR FAILED holdout gate "
                                        f"(acc={_lr_acc:.1%} < required={_lr_required:.0%}) — "
                                        f"entire training rejected."
                                    )
                                    send_notification(
                                        f"⚠️ [ASA] {self.symbol} — Quad model gate FAILED (LR)\n"
                                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                                        f"LR acc={_lr_acc:.1%} < {_lr_required:.0%} required\n"
                                        f"GNB+ET+SVM passed but LR failed — ALL FOUR rejected.\n"
                                        f"All models must clear {_lr_required:.0%} to go live.\n"
                                        f"⏳ Will retry after 100 new 1m bars."
                                    )
                                    self._retrain_df_1m          = df_1m
                                    self._retrain_df_5m          = df_5m
                                    self._failed_train_bar_count = len(df_1m)
                                    return
                                else:
                                    print(
                                        f"[ASA] {self.symbol}: LR passed holdout gate "
                                        f"(acc={_lr_acc:.1%} on {lr_n_signals} real setups)"
                                    )
                        except Exception as _lr_gate_err:
                            print(f"[ASA] {self.symbol}: LR accuracy gate error — {_lr_gate_err}")

                    _new_lr = lr_cal
                    print(
                        f"[ASA] {self.symbol}: LR+Isotonic trained — "
                        f"L2 | C=1.0 | lbfgs | cv=3 | {len(X_train_norm)} samples"
                        + (f" | acc={_lr_acc:.1%}" if _lr_acc is not None else "")
                    )

                except Exception as _lr_err:
                    tb = traceback.format_exc()
                    print(f"[ASA] {self.symbol}: LR training failed — {_lr_err}\n{tb}")
                    send_notification(
                        f"⚠️ [ASA] {self.symbol} — LR training failed\n"
                        f"All four models required — entire training REJECTED.\n"
                        f"{type(_lr_err).__name__}: {str(_lr_err)[:200]}\n"
                        f"Traceback: {tb.strip().splitlines()[-1]}"
                    )
                    self._retrain_df_1m          = df_1m
                    self._retrain_df_5m          = df_5m
                    self._failed_train_bar_count = len(df_1m)
                    return
            # Done before threshold calibration so the log print below can
            # reference the correct phase. Students continue on old normalizer
            # until the lock swap at the end of this function.
            _new_normalizer = train_normalizer if not guardian_only else None

            # ── THRESHOLD CALIBRATION — runs outside the lock (pure CPU) ────
            # Phase 1 uses ExtraTrees as the primary model, so the confidence
            # threshold must be calibrated on ET holdout probabilities — not GNB.
            # When ET is available (normal path), we score the holdout with ET
            # and find the F1-optimal threshold against ET's probability scale.
            # When ET training failed (self._extra_trees is None), we fall back
            # to calibrating on GNB (batch_clf) so the bot still has a threshold.
            # Applied on BOTH full retrain AND guardian_only paths since both
            # replace the Guardian and ExtraTrees.
            _holdout_ran = X_holdout_norm is not None and len(X_holdout_norm) >= 5
            if not _holdout_ran:
                holdout_accuracy  = None
                baseline_accuracy = None
            best_f1     = None
            best_thresh = 0.60

            if X_holdout_norm is not None and len(X_holdout_norm) >= 5:
                best_thresh   = 0.55
                best_f1       = -1.0

                # Use ET probabilities when available (ET is the Phase 1 primary).
                # Fall back to GNB probabilities if ET training failed this cycle.
                _thresh_model = _new_extra_trees if _new_extra_trees is not None else batch_clf
                holdout_proba = _thresh_model.predict_proba(X_holdout_norm)
                bear_proba    = holdout_proba[:, 0]
                bull_proba    = holdout_proba[:, 1]

                dir_mask   = y_holdout != 0
                y_ho_dir   = y_holdout[dir_mask]
                bull_p_dir = bull_proba[dir_mask]
                bear_p_dir = bear_proba[dir_mask]

                for thresh in [0.55, 0.60, 0.65, 0.70, 0.75]:
                    tp = fp = fn = 0
                    for i, true_label in enumerate(y_ho_dir):
                        pred_bull = bull_p_dir[i] >= thresh and bull_p_dir[i] >= bear_p_dir[i] * 1.5
                        pred_bear = bear_p_dir[i] >= thresh and bear_p_dir[i] >= bull_p_dir[i] * 1.5
                        pred_dir  = 1 if pred_bull else (-1 if pred_bear else 0)
                        if pred_dir != 0:
                            if pred_dir == true_label: tp += 1
                            else:                      fp += 1
                        if pred_dir != true_label:     fn += 1
                    precision = tp / max(tp + fp, 1)
                    recall    = tp / max(tp + fn, 1)
                    f1        = 2 * precision * recall / max(precision + recall, 1e-9)
                    if f1 > best_f1:
                        best_f1     = f1
                        best_thresh = thresh

                thresh_source = "ET" if _new_extra_trees is not None else "GNB-fallback"
                retrain_label = "guardian_only" if guardian_only else "full retrain"
                print(
                    f"[ASA] {self.symbol}: threshold={best_thresh:.2f} "
                    f"f1={best_f1:.3f} ({retrain_label}, calibrated on {thresh_source})"
                )

            # ── QUALITY CLASSIFIER (full retrain only) ──────────────────────
            # Trained on the same candidate bars as the direction classifier.
            # Each directional bar is binned into HIGH (top 33%) or LOW (bottom 33%)
            # quality tiers based on reward = MFE/ATR - (ALPHA × MAE/ATR).
            # Middle 33% is discarded — keeps only clear-cut quality separation.
            # Separate bull/bear classifiers prevent contradictory signal from
            # symmetric feature patterns appearing in both directions.
            # Gate: classifier only gets blocking rights after passing accuracy
            # threshold on holdout AND accumulating shadow trade live validation.
            _new_quality_clf_bull   = None
            _new_quality_clf_bear   = None
            _new_quality_thr_bull   = 0.60
            _new_quality_thr_bear   = 0.60
            _new_quality_acc_bull   = 0.0
            _new_quality_acc_bear   = 0.0
            if (not guardian_only or quality_only) and _new_extra_trees is not None:
                try:
                    _alpha    = AutonomousStrategyAgent.QUALITY_ALPHA
                    _high_pct = AutonomousStrategyAgent.QUALITY_HIGH_PCT
                    _low_pct  = AutonomousStrategyAgent.QUALITY_LOW_PCT
                    _min_acc  = AutonomousStrategyAgent.QUALITY_MIN_ACCURACY
                    eps       = 1e-9

                    def _compute_reward(bar_idx, lbl):
                        """Reward score: MFE/ATR - alpha*MAE/ATR in signal direction."""
                        atr_r    = max(float(df_1m["ATR"].iloc[bar_idx]), eps)
                        close_r  = float(df_1m["close"].iloc[bar_idx])
                        future_r = df_1m.iloc[bar_idx + 1: bar_idx + tuned_bars + 1]
                        if future_r.empty:
                            return None
                        if lbl == 1:
                            mfe_r = (float(future_r["high"].max())  - close_r) / atr_r
                            mae_r = (close_r - float(future_r["low"].min()))   / atr_r
                        else:
                            mfe_r = (close_r - float(future_r["low"].min()))   / atr_r
                            mae_r = (float(future_r["high"].max())  - close_r) / atr_r
                        return float(max(mfe_r, 0.0) - (_alpha * max(mae_r, 0.0)))

                    def _train_quality_clf(X_dir_tr, X_dir_ho, rewards_tr, rewards_ho,
                                          dir_label,
                                          X_dir_live=None, r_dir_live=None):
                        """Bin rewards into HIGH/LOW tiers, drop middle, train classifier.
                        Gate: holdout accuracy must beat QUALITY_MIN_ACCURACY.
                        Threshold: F1-optimal P(HIGH) on holdout — same approach as
                        the direction classifier so it is consistent and interpretable.
                        Returns (clf, threshold, accuracy) or (None, 0.60, 0.0).

                        X_dir_live / r_dir_live: live trade buffer samples injected
                        AFTER tier boundaries are locked to historical rewards only,
                        preventing live reward magnitudes from shifting percentile cuts
                        and retroactively relabelling old bars (boundary leakage fix).
                        """
                        if len(X_dir_tr) < 15 or len(X_dir_ho) < 8:
                            print(
                                f"[ASA] {self.symbol}: {dir_label} quality clf skipped — "
                                f"insufficient samples (train={len(X_dir_tr)} holdout={len(X_dir_ho)})"
                            )
                            return None, 0.60, 0.0

                        r_tr = np.array(rewards_tr, dtype=float)
                        r_ho = np.array(rewards_ho, dtype=float)

                        # ── TIER BOUNDARIES: locked to HISTORICAL training rewards only ──
                        # Live buffer rewards are intentionally excluded here.
                        # Including them would shift the percentile cuts based on recent
                        # run quality and retroactively relabel old bars (boundary leakage).
                        # Live samples are appended AFTER these cuts are computed.
                        high_cut = float(np.percentile(r_tr, 100 - _high_pct))
                        low_cut  = float(np.percentile(r_tr, _low_pct))

                        # ── FLAT DISTRIBUTION GUARD ───────────────────────────
                        # If reward distribution has no variance (e.g. all bars
                        # have identical MFE), high_cut == low_cut. Every sample
                        # would be labelled HIGH, LOW class would be empty, and
                        # the tier classifier would crash or silently misclassify.
                        # Minimum spread of 1e-6 guarantees distinct tier boundaries.
                        if abs(high_cut - low_cut) < 1e-6:
                            print(
                                f"[ASA] {self.symbol}: {dir_label} quality clf skipped — "
                                f"reward distribution too flat "
                                f"(high_cut={high_cut:.6f} low_cut={low_cut:.6f})"
                            )
                            return None, 0.60, 0.0

                        # Bin training bars: 1=HIGH, 0=LOW, drop middle
                        tier_tr, X_tr_kept = [], []
                        for i, r in enumerate(r_tr):
                            if r >= high_cut:
                                tier_tr.append(1); X_tr_kept.append(X_dir_tr[i])
                            elif r <= low_cut:
                                tier_tr.append(0); X_tr_kept.append(X_dir_tr[i])
                            # middle 33% silently dropped

                        # ── INJECT LIVE BUFFER — after tier boundaries are locked ──
                        # Boundaries are already frozen from historical rewards above.
                        # Live samples are binned using those same cuts so their labels
                        # are consistent with the historical training set.
                        if X_dir_live and r_dir_live:
                            _n_live_injected = 0
                            for _x_live, _r_live in zip(X_dir_live, r_dir_live):
                                if _r_live >= high_cut:
                                    tier_tr.insert(0, 1); X_tr_kept.insert(0, _x_live)
                                    _n_live_injected += 1
                                elif _r_live <= low_cut:
                                    tier_tr.insert(0, 0); X_tr_kept.insert(0, _x_live)
                                    _n_live_injected += 1
                                # live middle-tier samples dropped like historical ones
                            if _n_live_injected > 0:
                                print(
                                    f"[ASA] {self.symbol}: {dir_label} quality train enriched "
                                    f"with {_n_live_injected} live trades "
                                    f"(cuts: HIGH≥{high_cut:.3f} LOW≤{low_cut:.3f})"
                                )

                        # Bin holdout bars using SAME training boundaries
                        tier_ho, X_ho_kept = [], []
                        for i, r in enumerate(r_ho):
                            if r >= high_cut:
                                tier_ho.append(1); X_ho_kept.append(X_dir_ho[i])
                            elif r <= low_cut:
                                tier_ho.append(0); X_ho_kept.append(X_dir_ho[i])

                        n_tr_high = sum(1 for t in tier_tr if t == 1)
                        n_tr_low  = sum(1 for t in tier_tr if t == 0)
                        n_ho_high = sum(1 for t in tier_ho if t == 1)
                        n_ho_low  = sum(1 for t in tier_ho if t == 0)

                        if n_tr_high < 5 or n_tr_low < 5 or n_ho_high < 3 or n_ho_low < 3:
                            print(
                                f"[ASA] {self.symbol}: {dir_label} quality clf skipped — "
                                f"tier imbalance (tr: H={n_tr_high} L={n_tr_low} "
                                f"ho: H={n_ho_high} L={n_ho_low})"
                            )
                            return None, 0.60, 0.0

                        X_tr_arr  = np.vstack([train_normalizer.normalize(x)
                                               for x in X_tr_kept])
                        y_tr_arr  = np.array(tier_tr, dtype=int)
                        X_ho_arr  = np.vstack([train_normalizer.normalize(x)
                                               for x in X_ho_kept])
                        y_ho_arr  = np.array(tier_ho, dtype=int)

                        # Train with calibrated ET — same architecture as direction clf
                        et_q = ExtraTreesClassifier(
                            n_estimators     = 200,
                            max_depth        = 6,       # shallower — quality is noisier
                            max_features     = "sqrt",
                            min_samples_leaf = 5,
                            class_weight     = "balanced_subsample",
                            random_state     = 42,
                            n_jobs           = 1,
                        )
                        tscv_q = TimeSeriesSplit(n_splits=3)
                        clf_q  = CalibratedClassifierCV(
                            estimator = et_q,
                            method    = "isotonic",
                            cv        = tscv_q,
                        )
                        clf_q.fit(X_tr_arr, y_tr_arr)

                        # Gate: holdout accuracy
                        ho_preds = clf_q.predict(X_ho_arr)
                        accuracy = float(np.mean(ho_preds == y_ho_arr))

                        if accuracy < _min_acc:
                            print(
                                f"[ASA] {self.symbol}: {dir_label} quality clf FAILED gate — "
                                f"accuracy={accuracy:.3f} (need {_min_acc}) "
                                f"ho_high={n_ho_high} ho_low={n_ho_low}"
                            )
                            return None, 0.60, accuracy

                        # F1-optimal threshold on holdout P(HIGH)
                        ho_proba   = clf_q.predict_proba(X_ho_arr)
                        high_idx   = list(clf_q.classes_).index(1)
                        high_proba = ho_proba[:, high_idx]

                        best_f1_q  = -1.0
                        best_thr_q = 0.60
                        for thr_q in [0.55, 0.60, 0.65, 0.70, 0.75]:
                            preds_q = (high_proba >= thr_q).astype(int)
                            tp = int(np.sum((preds_q == 1) & (y_ho_arr == 1)))
                            fp = int(np.sum((preds_q == 1) & (y_ho_arr == 0)))
                            fn = int(np.sum((preds_q == 0) & (y_ho_arr == 1)))
                            prec = tp / max(tp + fp, 1)
                            rec  = tp / max(tp + fn, 1)
                            f1_q = 2 * prec * rec / max(prec + rec, 1e-9)
                            if f1_q > best_f1_q:
                                best_f1_q  = f1_q
                                best_thr_q = thr_q

                        print(
                            f"[ASA] {self.symbol}: {dir_label} quality clf TRAINED "
                            f"accuracy={accuracy:.3f} threshold={best_thr_q:.2f} "
                            f"f1={best_f1_q:.3f} "
                            f"(tr: H={n_tr_high} L={n_tr_low} "
                            f"ho: H={n_ho_high} L={n_ho_low})"
                        )
                        return clf_q, best_thr_q, accuracy

                    # ── Split by direction ────────────────────────────────────
                    train_idx_arr   = idx_arr[:split_idx]
                    holdout_idx_arr = idx_arr[split_idx + purge_gap:]

                    X_bull_tr, r_bull_tr, X_bear_tr, r_bear_tr = [], [], [], []
                    for i, (bar_idx, lbl) in enumerate(zip(train_idx_arr, y_train)):
                        r = _compute_reward(int(bar_idx), int(lbl))
                        if r is None:
                            continue
                        if lbl == 1:
                            X_bull_tr.append(X_train[i]); r_bull_tr.append(r)
                        else:
                            X_bear_tr.append(X_train[i]); r_bear_tr.append(r)

                    # ── Collect live trade buffer — passed to _train_quality_clf ──
                    # The buffer is parsed here into per-direction lists and handed
                    # to _train_quality_clf as separate arguments so it can inject
                    # them AFTER locking tier boundaries from historical rewards only.
                    # This prevents live reward magnitudes from shifting the percentile
                    # cuts and retroactively relabelling historical bars.
                    _live_buf = list(getattr(self, "_quality_trade_buffer", []))
                    _X_live_bull, _r_live_bull = [], []
                    _X_live_bear, _r_live_bear = [], []
                    for _entry in _live_buf:
                        _x_raw = _entry.get("x")
                        _r_raw = _entry.get("reward")
                        _d_raw = _entry.get("dir")
                        if _x_raw is None or _r_raw is None or _d_raw is None:
                            continue
                        if _d_raw == "bullish":
                            _X_live_bull.append(_x_raw); _r_live_bull.append(_r_raw)
                        else:
                            _X_live_bear.append(_x_raw); _r_live_bear.append(_r_raw)

                    X_bull_ho, r_bull_ho, X_bear_ho, r_bear_ho = [], [], [], []
                    for i, (bar_idx, lbl) in enumerate(zip(holdout_idx_arr, y_holdout)):
                        r = _compute_reward(int(bar_idx), int(lbl))
                        if r is None:
                            continue
                        if lbl == 1:
                            X_bull_ho.append(X_holdout[i]); r_bull_ho.append(r)
                        else:
                            X_bear_ho.append(X_holdout[i]); r_bear_ho.append(r)

                    # ── Train bull quality classifier ─────────────────────────
                    (clf_bull_q, thr_bull_q,
                     acc_bull_q) = _train_quality_clf(
                        X_bull_tr, X_bull_ho, r_bull_tr, r_bull_ho, "bull",
                        X_dir_live=_X_live_bull, r_dir_live=_r_live_bull,
                    )
                    # ── Train bear quality classifier ─────────────────────────
                    (clf_bear_q, thr_bear_q,
                     acc_bear_q) = _train_quality_clf(
                        X_bear_tr, X_bear_ho, r_bear_tr, r_bear_ho, "bear",
                        X_dir_live=_X_live_bear, r_dir_live=_r_live_bear,
                    )

                    _new_quality_clf_bull = clf_bull_q
                    _new_quality_clf_bear = clf_bear_q
                    _new_quality_thr_bull = thr_bull_q
                    _new_quality_thr_bear = thr_bear_q
                    _new_quality_acc_bull = acc_bull_q
                    _new_quality_acc_bear = acc_bear_q

                except Exception as _qc_err:
                    print(f"[ASA] {self.symbol}: quality classifier training error — {_qc_err}")
                    _new_quality_clf_bull = None
                    _new_quality_clf_bear = None

            # ── MAE POOL (full retrain only, computed outside the lock) ──────
            _new_mae_bull: deque = deque(maxlen=500)
            _new_mae_bear: deque = deque(maxlen=500)
            if not guardian_only:
                train_positions = idx_arr[:split_idx]
                for orig_bar_idx, label in zip(train_positions, y_train):
                    atr_here   = float(df_1m["ATR"].iloc[orig_bar_idx])
                    close_here = float(df_1m["close"].iloc[orig_bar_idx])
                    future     = df_1m.iloc[orig_bar_idx + 1: orig_bar_idx + tuned_bars + 1]
                    if label == 1:
                        actual_adverse = (close_here - float(future["low"].min())) / max(atr_here, 1e-9)
                        if actual_adverse > 0:
                            _new_mae_bull.append(min(actual_adverse, tuned_mae))
                    else:
                        actual_adverse = (float(future["high"].max()) - close_here) / max(atr_here, 1e-9)
                        if actual_adverse > 0:
                            _new_mae_bear.append(min(actual_adverse, tuned_mae))

            # ── ATOMIC MODEL SWAP ─────────────────────────────────────────────
            # ALL inference-critical attributes are written together under _model_lock.
            # get_signal takes a snapshot under the same lock — it never sees a
            # half-swapped state (e.g. new ET with old GNB/normalizer).
            # IMPORTANT: no self.* writes to inference attributes outside this block.
            # _batch_clf, _batch_normalizer, and _extra_trees are all local variables
            # above and are only published here.  HMM is also swapped atomically so
            # _decode_hmm_posteriors (event loop) never reads a new HMM with an old
            # regime_map or scaler.
            # The lock is held for microseconds — all CPU work is done above.
            with self._model_lock:
                self._batch_clf               = batch_clf
                self._batch_normalizer        = train_normalizer
                self._extra_trees             = _new_extra_trees   # updated on full retrain AND quality_only hourly retrain
                if _new_svm is not None:                           # guardian_only path skips SVM training — preserve existing
                    self._svm = _new_svm
                if _new_lr is not None:                            # guardian_only path skips LR training — preserve existing
                    self._lr = _new_lr
                # HMM: swap all three objects atomically so _decode_hmm_posteriors
                # never reads a new _hmm with a stale _hmm_regime_map or _hmm_scaler.
                if hasattr(self, "_new_hmm"):
                    self._hmm            = self._new_hmm
                    self._hmm_regime_map = self._new_hmm_regime_map
                    self._hmm_scaler     = self._new_hmm_scaler
                    del self._new_hmm, self._new_hmm_regime_map, self._new_hmm_scaler
                self._confidence_threshold    = best_thresh
                self.model_ready              = True
                self._suspended               = False
                self._suspended_by_degradation = False
                self._guardian_win_rate_suspended = False
                self._last_batch_retrain_time    = tm.time()
                self._last_hourly_retrain_passed = True   # signal success to scheduler callback
                if not guardian_only:
                    self.normalizer                = train_normalizer
                    self._live_updates_since_batch = 0
                    self._mae_bull                 = _new_mae_bull
                    self._mae_bear                 = _new_mae_bear
                    # Clear student prediction accuracy logs — PAC and SGD have been
                    # re-warmed on batch data with a new normalizer. Their old accuracy
                    # history belongs to a different feature space and must not carry
                    # over. Both children must re-earn their 75% gate from scratch.
                    self._pac_pred_log = deque(maxlen=100)
                    self._sgd_pred_log = deque(maxlen=100)
                    # Clear regime outcome log — new cold-start means new HMM with
                    # potentially different regime definitions. Old win rates no
                    # longer map to the same market states. Must re-learn from scratch.
                    self._regime_outcome_log = deque(maxlen=500)
                # Quality classifiers — full retrain only (guardian_only leaves them unchanged).
                # Always replace on full retrain — clear old even if new failed gate
                # so a stale passing model from a previous regime doesn't linger.
                if not guardian_only or quality_only:
                    # On hourly retrain (quality_only=True): only replace quality classifiers
                    # if the new ones were actually trained successfully. If they failed
                    # (_new_quality_clf_bull/bear is None) keep the existing ones untouched
                    # rather than wiping live-validated classifiers with nothing.
                    _quality_trained = _new_quality_clf_bull is not None or _new_quality_clf_bear is not None
                    if not guardian_only or _quality_trained:
                        self._quality_clf_bull     = _new_quality_clf_bull
                        self._quality_clf_bear     = _new_quality_clf_bear
                        self._quality_thr_bull     = _new_quality_thr_bull
                        self._quality_thr_bear     = _new_quality_thr_bear

                        if not guardian_only:
                            # Cold-start / degradation full retrain — architecture may have
                            # changed (new features, new label params). Shadow counters must
                            # restart from zero so the new model re-earns its blocking rights
                            # on the current feature space before it can veto live signals.
                            self._quality_acc_bull     = _new_quality_acc_bull
                            self._quality_acc_bear     = _new_quality_acc_bear
                            self._quality_shadow_bull  = 0
                            self._quality_shadow_bear  = 0
                            self._quality_gate_active  = False
                            self._quality_gate_notified = False
                        else:
                            # ── HOURLY RETRAIN: accuracy-delta guard ─────────────────
                            # Shadow credits earned under a previous classifier are only
                            # valid if the new classifier is not meaningfully weaker.
                            # If accuracy drops by more than QUALITY_ACC_DROP_TOLERANCE,
                            # reset the shadow counter so the weaker model re-earns its
                            # blocking rights from scratch — it hasn't proven itself on
                            # the current regime yet.
                            # If accuracy is within tolerance or improves, shadow count
                            # is preserved and the gate stays active — no warm-up needed.
                            QUALITY_ACC_DROP_TOLERANCE = 0.10  # 10 pp drop triggers reset

                            _prev_acc_bull = getattr(self, "_quality_acc_bull", 0.0)
                            _prev_acc_bear = getattr(self, "_quality_acc_bear", 0.0)
                            _drop_bull = _prev_acc_bull - _new_quality_acc_bull
                            _drop_bear = _prev_acc_bear - _new_quality_acc_bear

                            self._quality_acc_bull = _new_quality_acc_bull
                            self._quality_acc_bear = _new_quality_acc_bear

                            _reset_bull = _new_quality_clf_bull is not None and _drop_bull > QUALITY_ACC_DROP_TOLERANCE
                            _reset_bear = _new_quality_clf_bear is not None and _drop_bear > QUALITY_ACC_DROP_TOLERANCE

                            if _reset_bull:
                                self._quality_shadow_bull  = 0
                                self._quality_gate_active  = False
                                self._quality_gate_notified = False
                                print(
                                    f"[ASA] {self.symbol}: bull quality acc dropped "
                                    f"{_prev_acc_bull:.1%} → {_new_quality_acc_bull:.1%} "
                                    f"(>{QUALITY_ACC_DROP_TOLERANCE:.0%} tolerance) — shadow counter reset."
                                )
                                send_notification(
                                    f"⚠️ [ASA] {self.symbol} — Quality bull accuracy dropped\n"
                                    f"{_prev_acc_bull:.1%} -> {_new_quality_acc_bull:.1%} "
                                    f"(tolerance={QUALITY_ACC_DROP_TOLERANCE:.0%})\n"
                                    f"Shadow counter reset — re-earning blocking rights."
                                )

                            if _reset_bear:
                                self._quality_shadow_bear  = 0
                                self._quality_gate_active  = False
                                self._quality_gate_notified = False
                                print(
                                    f"[ASA] {self.symbol}: bear quality acc dropped "
                                    f"{_prev_acc_bear:.1%} → {_new_quality_acc_bear:.1%} "
                                    f"(>{QUALITY_ACC_DROP_TOLERANCE:.0%} tolerance) — shadow counter reset."
                                )
                                send_notification(
                                    f"⚠️ [ASA] {self.symbol} — Quality bear accuracy dropped\n"
                                    f"{_prev_acc_bear:.1%} -> {_new_quality_acc_bear:.1%} "
                                    f"(tolerance={QUALITY_ACC_DROP_TOLERANCE:.0%})\n"
                                    f"Shadow counter reset — re-earning blocking rights."
                                )

                            if not _reset_bull and not _reset_bear:
                                # Accuracy stable or improved — shadow credits remain valid.
                                print(
                                    f"[ASA] {self.symbol}: quality acc stable — "
                                    f"bull {_prev_acc_bull:.1%}→{_new_quality_acc_bull:.1%} "
                                    f"bear {_prev_acc_bear:.1%}→{_new_quality_acc_bear:.1%} "
                                    f"shadow preserved (bull={self._quality_shadow_bull} bear={self._quality_shadow_bear})."
                                )
                    else:
                        print(f"[ASA] {self.symbol}: hourly quality retrain produced no classifiers — existing quality classifiers retained.")

            # Store df snapshots outside the lock — only read by _revalidate
            # (background thread), which checks _training_in_progress first.
            self._retrain_df_1m = df_1m.copy()
            self._retrain_df_5m = df_5m.copy()
            # Phase counter reset: only on full retrain path (done above).
            bull_count = int(np.sum(y_train == 1))
            bear_count = int(np.sum(y_train == -1))
            total      = max(len(X_train), 1)

            # Win rate = % of valid (non-neutral) labels that were profitable (1)
            win_rate = bull_count / max(valid, 1) if valid > 0 else 0.0

            # Holdout metrics summary
            ho_acc_str   = f"{holdout_accuracy:.1%}" if holdout_accuracy is not None else "N/A"
            et_acc_str   = f"{_et_acc:.1%}" if _et_acc is not None else "N/A"
            baseline_str = f"{baseline_accuracy:.0%}" if baseline_accuracy is not None else "N/A"
            thresh_str   = f"{self._confidence_threshold:.2f}"
            f1_str       = f"{best_f1:.3f}" if best_f1 is not None else "N/A"
            et_status    = "✅ Active" if _new_extra_trees is not None else "⚠️ Failed gate — training rejected"

            # Flag whether this was a retry (failed before) or a first-time pass
            retry_count  = getattr(self, "_failed_retry_count", 0)

            if guardian_only and quality_only:
                # Hourly retrain — GaussianNB + ET + quality classifiers refreshed.
                # Students, normalizer, and live counters are preserved.
                send_notification(
                    "[ASA] 🔄 " + self.symbol + ": Hourly retrain complete\n"
                    "━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ GNB Acc       : {ho_acc_str} (real setups only)\n"
                    f"🌲 ET Status     : {et_status}\n"
                    f"🔵 SVM Acc       : {f'{_svm_acc:.1%}' if _svm_acc is not None else 'N/A'}\n"
                    f"📐 LR Acc        : {f'{_lr_acc:.1%}' if _lr_acc is not None else 'N/A'}\n"
                    f"⚡ F1 score      : {f1_str}\n"
                    f"🔒 Threshold     : {thresh_str}\n"
                    f"📊 Train bars    : {len(X_train)}"
                )
                print(f"[ASA] {self.symbol}: Hourly retrain complete — gnb_acc={ho_acc_str} et={et_status} f1={f1_str}")
            elif guardian_only:
                # Legacy Guardian-only — send a focused notification.
                msg = (
                    "[ASA] 🔄 " + self.symbol + ": Daily Guardian refreshed\n"
                    "━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"📊 Train bars    : {len(X_train)}\n"
                    f"🛡️ GNB Acc       : {ho_acc_str} (real setups only)\n"
                    f"⚡ F1 score      : {f1_str}\n"
                    f"🔒 Threshold     : {thresh_str} (preserved)"
                )
                print(f"[ASA] {self.symbol}: Guardian refreshed — train={len(X_train)} gnb_acc={ho_acc_str} f1={f1_str}")
                send_notification(msg)
            else:
                train_label = f"Model Trained & Active! (after {retry_count} retry candles)" \
                              if retry_count > 0 else "Model Trained & Active!"
                send_notification(
                    f"🤖 [ASA] ✅ {self.symbol} — {train_label}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"📊 Training Bars     : {len(X_train)}\n"
                    f"✅ Valid Setups      : {valid} ({100 * valid / total:.1f}%)\n"
                    f"📈 Bull Signals      : {bull_count}\n"
                    f"📉 Bear Signals      : {bear_count}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ GNB Acc           : {ho_acc_str} (Guardian — real setups)\n"
                    f"🌲 ET Acc            : {et_acc_str} (ExtraTrees — real setups)\n"
                    f"🌲 ET Status         : {et_status}\n"
                    f"🔵 SVM Acc           : {f'{_svm_acc:.1%}' if _svm_acc is not None else 'N/A'}\n"
                    f"📐 LR Acc            : {f'{_lr_acc:.1%}' if _lr_acc is not None else 'N/A'}\n"
                    f"📏 Required          : {baseline_str} (all four models)\n"
                    f"⚡ Best F1 Score     : {f1_str}\n"
                    f"🔒 Conf Threshold    : {thresh_str}"
                )

        except Exception as e:
            send_notification(f"[ASA BATCH TRAIN ERROR] {self.symbol}: {e}")
            traceback.print_exc()
            send_notification(
                "[ASA] " + self.symbol + " - Batch Train Crashed\n"
                "Error: " + type(e).__name__ + ": " + str(e)[:200] + "\n"
                "Will retry after 100 new 1m bars."
            )

    # ─────────────────────────────────────────────────────────────────────────
    # LIVE INCREMENTAL UPDATE — called every candle close
    # Trains on the bar 20 positions ago (its forward window is now complete).
    # Uses partial_fit — no retraining from scratch ever.
    # ─────────────────────────────────────────────────────────────────────────

    def update_live(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame, df_1m_full: pd.DataFrame = None):
        """
        Called every confirmed candle close.
        1. Trains on the bar 20 positions ago (forward window now complete).
        2. Every REVALIDATION_INTERVAL updates, re-runs the holdout check on
           the most recent 20% of accumulated bars and suspends signals if
           accuracy has dropped to majority-class level (drift detected).
        3. If model_ready is False (initial batch train failed validation),
           keep accumulating candles and retry batch train every 100 bars (NEW_BARS_NEEDED)
           so the ASA can self-improve as more live data arrives.

        df_1m      : 2000-bar signal df — used for live partial_fit
        df_5m      : signal df — context lookup only (1000 bars sufficient)
        df_1m_full : 5000-bar df for batch retrain — only needed when model_ready=False
        """
        if not self.model_ready:
            # Count candles seen since last failed attempt.
            # _failed_retry_count is a pure candle counter — increments every bar
            # while model_ready=False. This is the correct gate because df_1m_full
            # is always exactly maxlen=5000 bars (deque pushes old bars out as new
            # ones arrive), so len(df_1m_full) - _failed_train_bar_count is always
            # 0 and the bar-delta gate would never open. Using a candle counter
            # instead measures real elapsed time regardless of deque size.
            self._failed_retry_count = getattr(self, "_failed_retry_count", 0) + 1
            new_bars_since_fail = self._failed_retry_count
            NEW_BARS_NEEDED = 100

            # force_retrain bypasses the 100-bar gate — set externally via
            # asa_force_retrain.py after tuning label parameters locally.
            should_retry = new_bars_since_fail >= NEW_BARS_NEEDED or self.force_retrain

            if should_retry:
                if self.force_retrain:
                    print(f"[ASA] {self.symbol}: FORCE RETRAIN requested — bypassing 100-bar gate.")
                    self.force_retrain = False   # clear immediately so it doesn't loop
                self._failed_retry_count = 0   # reset counter for next retry window

                # Refuse to retry without the full 5000-bar df — training on the
                # 2000-bar signal df produces a severely overfit model (190 bars,
                # 100% valid setups) because the label pool is too thin.
                if df_1m_full is None or len(df_1m_full) < 5000:
                    print(
                        f"[ASA] {self.symbol}: retry skipped — df_1m_full unavailable or "
                        f"under 5000 bars ({len(df_1m_full) if df_1m_full is not None else 0}). "
                        f"Waiting for next candle with full history."
                    )
                    return

                df_1m_retry = df_1m_full
                df_5m_retry = df_5m  # 5m is context-only — current signal df is sufficient

                # Guard: don't spawn a new thread if one is already running.
                # _training_in_progress is set inside _batch_train before work begins
                # and cleared in the finally block, so this check is always accurate.
                if self._training_in_progress:
                    print(f"[ASA] {self.symbol}: retry skipped — batch train already in progress.")
                    return

                print(
                    f"[ASA] {self.symbol}: retrying batch train — "
                    f"{new_bars_since_fail} new bars since last attempt "
                    f"({len(df_1m_retry)} 1m bars available for training)."
                )
                send_notification(
                    f"⏳ [ASA] {self.symbol} — Batch Training Started (Retry)\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"📊 1m Bars       : {len(df_1m_retry)}\n"
                    f"🆕 Candles since last attempt: {new_bars_since_fail}\n"
                    f"⏱️  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC\n"
                    f"Grid search + training in background — result will follow shortly."
                )
                async def _run_retry():
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None, self._batch_train,
                        df_1m_retry.copy(), df_5m_retry.copy()
                    )
                    # If the retry passed holdout, flag an immediate DB save.
                    # check_trade_signal checks _needs_immediate_save after every
                    # update_live call and triggers _save_asa on the next candle —
                    # no need to pass signal_checker into update_live.
                    if self.model_ready:
                        self._needs_immediate_save = True
                        self._asa_trained = True
                        print(f"[ASA] {self.symbol}: retry passed — flagged for immediate DB save.")
                # update_live is called from within async check_trade_signal,
                # so the event loop is always running here — get_running_loop() is safe.
                asyncio.get_running_loop().create_task(_run_retry())
            return   # model not ready — do not attempt partial_fit

        # ── DAILY GUARDIAN RETRAIN ───────────────────────────────────────────
        # Retrain the Gaussian on the freshest 5000-bar window once every 24h.
        # The PAC/SGD student models adapt continuously via partial_fit, but the
        # Guardian (GaussianNB) is frozen after initial_train — it never sees new
        # market data unless explicitly retrained. Without this, the Guardian
        # grows stale and its predictions reflect historical conditions that may
        # no longer hold, which degrades the fallback safety net.
        #
        # The retrain runs in a background thread (same path as initial_train)
        # so it never blocks the event loop. The existing threading lock inside
        # _batch_train prevents concurrent runs if a retrain is already in flight.
        #
        # Only fires when model_ready=True so it never interferes with the
        # pre-train retry path above. Also skips if df_1m_full is unavailable
        # or a training run is already in progress.
        now_ts         = tm.time()
        daily_interval = getattr(self, "_DAILY_RETRAIN_INTERVAL", 3600.0)

        # ── HOURLY RETRAIN ESCALATION SCHEDULER ──────────────────────────────
        # Stage 0 — normal:           retrain every 1h (guardian_only + quality_only)
        # Stage 1 — 2 failures:       immediately trigger full cold-start retrain
        # Stage 2 — cold-start fails: suspend trading, retry every 4h
        # Alert   — 24h silence:      high-priority Telegram for manual review

        _hourly_suspended = getattr(self, "_hourly_suspended",    False)
        _suspend_until    = getattr(self, "_hourly_suspend_until", 0.0)
        _silent_since     = getattr(self, "_hourly_silent_since",  0.0)
        _alert_sent       = getattr(self, "_hourly_alert_sent",    False)

        # ── 24h SILENT ALERT ─────────────────────────────────────────────────
        if (_hourly_suspended and _silent_since > 0
                and not _alert_sent
                and (now_ts - _silent_since) >= 86400.0):
            self._hourly_alert_sent = True
            send_notification(
                f"\U0001f6a8 [ASA] {self.symbol} \u2014 24h SILENCE ALERT\n"
                f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
                f"Trading has been suspended for 24+ hours.\n"
                f"All retrain attempts have failed the 75% holdout gate.\n"
                f"Market regime may have structurally changed.\n"
                f"Manual review recommended.\n"
                f"Bot will continue retrying every 4h automatically."
            )

        # ── SUSPENDED: 4h RETRY CYCLE ────────────────────────────────────────
        if (_hourly_suspended
                and df_1m_full is not None
                and len(df_1m_full) >= 5000
                and not self._training_in_progress
                and now_ts >= _suspend_until):
            self._hourly_suspend_until = now_ts + 14400.0
            _hours_suspended = (now_ts - _silent_since) / 3600.0 if _silent_since > 0 else 0.0
            df_1m_snap = df_1m_full.copy()
            df_5m_snap = df_5m.copy()
            _sym = self.symbol

            async def _run_suspension_retry():
                self._last_hourly_retrain_passed = False
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None, self._batch_train, df_1m_snap, df_5m_snap, False
                )
                if self._last_hourly_retrain_passed:
                    self._hourly_suspended   = False
                    self._hourly_fail_count  = 0
                    self._hourly_alert_sent  = False
                    self._hourly_silent_since = 0.0
                    self._suspended          = False
                    self._suspended_by_degradation = False
                    send_notification(
                        f"\u2705 [ASA] {_sym} \u2014 Suspension LIFTED\n"
                        f"Cold-start retrain passed after {_hours_suspended:.1f}h silence.\n"
                        f"Trading resumed. Hourly retrain cycle restarted.\n"
                        f"Saving new model to DB..."
                    )
                    # Save immediately — the bot may have been suspended for hours.
                    # The DB still holds the old pre-suspension model. Without this
                    # save a restart would reload that stale model and re-trigger
                    # the escalation path unnecessarily.
                    try:
                        loop_save = asyncio.get_running_loop()
                        loop_save.create_task(_signal_checker_ref._save_asa(_sym))
                    except Exception as _se:
                        print(f"[ASA] {_sym}: post-suspension DB save failed — {_se}")
                else:
                    send_notification(
                        f"\U0001f534 [ASA] {_sym} \u2014 4h retry FAILED\n"
                        f"Cold-start retrain still below 75% gate.\n"
                        f"Suspended {_hours_suspended:.1f}h. Next retry in 4h."
                    )

            print(f"[ASA] {self.symbol}: suspended — 4h cold-start retry "
                  f"({_hours_suspended:.1f}h since suspension).")
            send_notification(
                f"\U0001f504 [ASA] {self.symbol} \u2014 Batch Training Started (4h Retry)\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⏸️  Suspended     : {_hours_suspended:.1f}h\n"
                f"📊 1m Bars       : {len(df_1m_full)}\n"
                f"⏱️  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC\n"
                f"Running full grid search + cold-start retrain — result will follow shortly."
            )
            asyncio.get_running_loop().create_task(_run_suspension_retry())

        # ── NORMAL HOURLY RETRAIN (Stage 0) ──────────────────────────────────
        elif not _hourly_suspended:
            time_since_retrain = now_ts - getattr(self, "_last_batch_retrain_time", 0.0)

            if (time_since_retrain >= daily_interval
                    and df_1m_full is not None
                    and len(df_1m_full) >= 5000
                    and not self._training_in_progress):
                self._last_batch_retrain_time    = now_ts
                self._last_hourly_retrain_passed = False
                df_1m_daily = df_1m_full.copy()
                df_5m_daily = df_5m.copy()
                _sym = self.symbol

                async def _run_hourly_retrain():
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None, self._batch_train, df_1m_daily, df_5m_daily, True
                    )

                    if self._last_hourly_retrain_passed:
                        self._hourly_fail_count = 0
                        return

                    # Failure
                    self._hourly_fail_count = getattr(self, "_hourly_fail_count", 0) + 1
                    _fc = self._hourly_fail_count

                    if _fc < 2:
                        print(f"[ASA] {_sym}: hourly retrain failed (attempt {_fc}/2). "
                              f"Will retry next hour.")
                        return

                    # Stage 1 — 2 consecutive failures: trigger cold-start
                    send_notification(
                        f"\u26a0\ufe0f [ASA] {_sym} \u2014 2 consecutive hourly retrains FAILED\n"
                        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
                        f"Hourly models cannot reach 75% gate on current data.\n"
                        f"Triggering full cold-start retrain to attempt regime reset.\n"
                        f"Existing models remain active during retrain."
                    )
                    print(f"[ASA] {_sym}: 2 consecutive hourly failures — escalating to cold-start.")

                    self._last_hourly_retrain_passed = False
                    loop2 = asyncio.get_running_loop()
                    await loop2.run_in_executor(
                        None, self._batch_train, df_1m_daily, df_5m_daily, False
                    )

                    if self._last_hourly_retrain_passed:
                        self._hourly_fail_count = 0
                        send_notification(
                            f"\u2705 [ASA] {_sym} \u2014 Cold-start retrain PASSED\n"
                            f"Market regime successfully reset.\n"
                            f"Hourly retrain cycle restarted from new baseline.\n"
                            f"Saving new model to DB..."
                        )
                        # Save immediately — periodic 50-update save may not fire
                        # before a restart, losing the new regime model entirely.
                        try:
                            loop_save = asyncio.get_running_loop()
                            loop_save.create_task(_signal_checker_ref._save_asa(_sym))
                        except Exception as _se:
                            print(f"[ASA] {_sym}: post cold-start DB save failed — {_se}")
                        return

                    # Stage 2 — cold-start failed: suspend trading
                    self._hourly_suspended         = True
                    self._hourly_suspend_until     = tm.time() + 14400.0
                    self._hourly_silent_since      = tm.time()
                    self._hourly_alert_sent        = False
                    self._suspended                = True
                    self._suspended_by_degradation = True
                    send_notification(
                        f"\U0001f534 [ASA] {_sym} \u2014 TRADING SUSPENDED\n"
                        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
                        f"Hourly retrain failed twice AND cold-start failed.\n"
                        f"Current market conditions cannot produce a 75% model.\n"
                        f"Trading suspended to protect capital.\n"
                        f"Bot will retry automatically every 4h.\n"
                        f"You will be alerted after 24h if silence continues."
                    )
                    print(f"[ASA] {_sym}: all retrains failed — trading suspended. 4h retry scheduled.")

                print(f"[ASA] {self.symbol}: 1h elapsed — triggering hourly retrain "
                      f"(ET + GaussianNB + quality classifiers).")
                asyncio.get_running_loop().create_task(_run_hourly_retrain())

        try:
            # ── GUARDIAN SHADOW PROBE RESOLUTION ─────────────────────────────
            # On every bar close, check if any pending shadow probes have had
            # enough bars elapse to measure their virtual outcome. This drives
            # performance-based recovery of a suspended Guardian without needing
            # real traded positions to close.
            if self._guardian_win_rate_suspended or self._guardian_shadow_probes:
                self._resolve_guardian_shadow_probes(df_1m)

            # ── HMM: decode current regime posteriors every bar ───────────────
            # Lightweight — reads last 50 bars, no retraining. Must run before
            # x_arr is built below so _hmm_posteriors is current for this bar.
            if self._hmm is not None:
                self._decode_hmm_posteriors(df_1m, df_5m=df_5m)

            # Use the auto-tuner's chosen bars value so the forward window is
            # truly complete. The class-level LABEL_MAX_BARS default (20) may be
            # shorter than _tuned_bars (up to 90), which would cause partial_fit
            # to label bars whose outcome window isn't finished yet.
            _tb_live = getattr(self, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS)
            target = len(df_1m) - (_tb_live + 1)   # forward window now complete
            if target < 50:
                return

            feats = self._build_features(df_1m, df_5m, target)
            if feats is None:
                return

            x_arr = np.array([feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
            # LEAKAGE FIX: inject HMM posteriors decoded for the TARGET bar,
            # not the current live bar. Using self._hmm_posteriors (current bar)
            # on a past training target leaks future regime information into
            # the feature vector. _get_hmm_posteriors_for_bar decodes the regime
            # at the exact historical position being labelled.
            hmm_indices = self._get_hmm_feature_indices()
            x_arr[hmm_indices] = self._get_hmm_posteriors_for_bar(df_1m, target, df_5m=df_5m)
            if np.any(np.isnan(x_arr)) or np.any(np.isinf(x_arr)):
                return

            # ── LEAKAGE FIX: only train on every TRAIN_STRIDE-th bar ────────
            # Use a session-relative counter instead of (target % N) which is
            # an absolute-index modulo that fires unpredictably across restarts
            # and window slides as old bars drop off the rolling df_1m.
            # The counter increments every call — guaranteed cadence regardless
            # of restarts. Stride matches TRAIN_STRIDE (batch training density)
            # so the live students update at the same frequency as batch training.
            _live_stride = AutonomousStrategyAgent.TRAIN_STRIDE
            self._partial_fit_call_counter = getattr(self, "_partial_fit_call_counter", 0) + 1
            _should_train_this_bar = (self._partial_fit_call_counter % _live_stride == 0)
            if _should_train_this_bar:
                label = self._label_bar(
                    df_1m, target,
                    min_mfe_atr=getattr(self, "_tuned_mfe",  None),
                    max_mae_atr=getattr(self, "_tuned_mae",  None),
                    max_bars   =getattr(self, "_tuned_bars", None),
                )
                # Normaliser update BEFORE partial_fit but AFTER labelling.
                self.normalizer.update(x_arr)
                # Only train on directional bars — class 0 causes the model to
                # learn "do nothing" as the dominant pattern. The confidence
                # threshold already acts as the hold gate at inference time.
                if label != 0:
                    # Use self.normalizer directly — _snap_normalizer only exists in get_signal
                    x_norm = self.normalizer.normalize(x_arr)

                    # ── STUDENT ACCURACY TRACKING ─────────────────────────────
                    # Ask each model to predict BEFORE partial_fit updates weights.
                    # This is a true out-of-sample check — the model hasn't seen
                    # this bar yet. Compare prediction to actual label and log.
                    # Only meaningful once the model has had at least one fit.
                    if self._pac_ready:
                        try:
                            pac_pred = self.pac.predict(x_norm.reshape(1, -1))[0]
                            self._pac_pred_log.append(int(pac_pred) == int(label))
                        except Exception:
                            pass
                    try:
                        # SGD has no ready flag — guard with try/except
                        sgd_pred = self.clf.predict(x_norm.reshape(1, -1))[0]
                        self._sgd_pred_log.append(int(sgd_pred) == int(label))
                    except Exception:
                        pass

                    # ── SUSPENSION GATE: pause PAC/SGD partial_fit ────────────
                    # During Guardian win rate suspension or full model suspension,
                    # the market is in a regime the model was not trained on.
                    # Continuing to partial_fit during this period corrupts PAC/SGD
                    # weights with losing-regime data, extending the losing streak
                    # beyond the suspension period. Pause learning until the regime
                    # recovers. The normalizer and pred logs continue updating —
                    # they track the live distribution independently of trade quality.
                    _is_suspended_now = (
                        getattr(self, "_suspended", False) or
                        getattr(self, "_guardian_win_rate_suspended", False)
                    )
                    if not _is_suspended_now:
                        # Sample weights removed from live partial_fit — static batch
                        # weights locked in class imbalance from historical data and
                        # prevent PAC/SGD from adapting to the current live regime.
                        self.clf.partial_fit(x_norm.reshape(1, -1), np.array([label]), classes=self._CLASSES)
                        self.pac.partial_fit(x_norm.reshape(1, -1), np.array([label]), classes=self._CLASSES)
                    else:
                        print(f"[ASA] {self.symbol}: PAC/SGD partial_fit paused — suspended during losing regime.")
                    self._pac_ready = True

                    # ── PHASE COUNTER: count actual directional fits only ─────
                    # Must count directional partial_fit calls, NOT all stride bars.
                    # Neutral (label=0) bars skip partial_fit so including them
                    # would promote the model to Phase 2/3 before the Students
                    # have received enough real training examples.
                    self._live_updates_since_batch = getattr(self, "_live_updates_since_batch", 0) + 1

                    # ── REVALIDATION COUNTER ─────────────────────────────────
                    self._train_steps_since_revalidation = getattr(self, "_train_steps_since_revalidation", 0) + 1
                    if self._train_steps_since_revalidation >= self._revalidation_interval:
                        self._train_steps_since_revalidation = 0
                        # Run in executor — _revalidate rebuilds features for ~40 bars
                        # and must not block the event loop. Snapshots of df_1m/df_5m
                        # are copied so the background thread never races with live updates.
                        _df1_snap = df_1m.copy()
                        _df5_snap = df_5m.copy()
                        try:
                            loop = asyncio.get_running_loop()
                            loop.run_in_executor(None, self._revalidate, _df1_snap, _df5_snap)
                        except RuntimeError:
                            # No running loop (e.g. called from a test) — fall back to sync
                            self._revalidate(_df1_snap, _df5_snap)

                # ── LIVE MAE POOL: feeds stop sizing with current market data ────
                if label != 0:
                    atr_here   = float(df_1m["ATR"].iloc[target])
                    close_here = float(df_1m["close"].iloc[target])
                    _tb = getattr(self, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS)
                    future     = df_1m.iloc[target + 1: target + _tb + 1]
                    _tuned_mae_live = getattr(self, "_tuned_mae", AutonomousStrategyAgent.LABEL_MAX_MAE)
                    if label == 1:
                        actual_adverse = (close_here - float(future["low"].min())) / max(atr_here, 1e-9)
                        if actual_adverse > 0:
                            self._mae_bull.append(min(actual_adverse, _tuned_mae_live))
                    else:
                        actual_adverse = (float(future["high"].max()) - close_here) / max(atr_here, 1e-9)
                        if actual_adverse > 0:
                            self._mae_bear.append(min(actual_adverse, _tuned_mae_live))

            else:
                # Non-training bar: still update normaliser so the EMA mean and
                # Welford variance track the live feature distribution continuously.
                # Without this, the normaliser would only see 1-in-20 bars and its
                # running statistics would be far too sparse to track regime shifts.
                self.normalizer.update(x_arr)

            # _live_update_count tracks total candles processed — used for
            # phase detection in get_signal and logging in _revalidate.
            # Revalidation is now triggered by training steps, not raw candles.
            self._live_update_count += 1

            # Keep df snapshots fresh for revalidation. Use copies so the stored
            # reference is a point-in-time snapshot — not a live view that
            # accumulates new rows every bar, which would cause _revalidate's
            # 20% holdout window to shift silently on every call.
            self._retrain_df_1m = df_1m.copy()
            self._retrain_df_5m = df_5m.copy()

        except Exception as e:
            send_notification(f"[ASA UPDATE ERROR] {self.symbol}: {e}")
            traceback.print_exc()

    def _revalidate(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame):
        """
        Re-runs the holdout check on the most recent 20% of accumulated
        independent samples. If accuracy no longer beats the majority-class
        baseline, suspends signal generation until the next revalidation pass.

        Uses the same 20-bar stride sampling so the check is consistent with
        how the model was originally trained and validated.
        """
        try:
            # Use _tuned_bars (auto-tuner selected, up to 90) — NOT the class-level
            # LABEL_MAX_BARS default (20). If the tuner picked 90 bars but revalidation
            # sampled with a 20-bar window, it would label bars whose forward window
            # is incomplete, measuring a different distribution than training.
            LABEL_WINDOW = getattr(self, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS)
            WARMUP       = 50

            # Sample the most recent 20% of the available data as a rolling holdout
            # Stride reduced from 20 to 10 to yield more candidates for revalidation
            # (addresses sample size starvation: 20% of 2000 = 400 bars → ~18 candidates with stride 20)
            total_candidates = list(range(WARMUP, len(df_1m) - LABEL_WINDOW, 10))
            if len(total_candidates) < 10:
                return   # not enough data yet to be meaningful

            holdout_indices = total_candidates[int(len(total_candidates) * 0.80):]

            X_val, y_val = [], []
            for idx in holdout_indices:
                feats = self._build_features(df_1m, df_5m, idx)
                if feats is None:
                    continue
                label = self._label_bar(
                    df_1m, idx,
                    min_mfe_atr=getattr(self, "_tuned_mfe",  None),
                    max_mae_atr=getattr(self, "_tuned_mae",  None),
                    max_bars   =getattr(self, "_tuned_bars", None),
                )
                x_arr = np.array([feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
                # Use per-bar historical posteriors for revalidation accuracy
                hmm_indices = self._get_hmm_feature_indices()
                x_arr[hmm_indices] = self._get_hmm_posteriors_for_bar(df_1m, idx, df_5m=df_5m)
                if np.any(np.isnan(x_arr)) or np.any(np.isinf(x_arr)):
                    continue
                X_val.append(x_arr)
                y_val.append(label)

            if len(X_val) < 5:
                return

            # ── NORMALISER LEAKAGE FIX ───────────────────────────────────────
            # self.normalizer has been updated by every partial_fit call,
            # including on the bars that form this validation set.
            # Scoring them with the same normaliser leaks their distribution
            # into the check. Instead we snapshot the current normaliser state
            # and use it read-only for this evaluation — no further updates.
            # IMPORTANT: use _ema_mean (not mean) so the frozen transform
            # matches exactly what normalize() does during live inference.
            frozen_mean = self.normalizer._ema_mean.copy()
            frozen_std  = np.sqrt(self.normalizer.M2 / max(self.normalizer.n - 1, 1))
            frozen_std  = np.where(frozen_std < 1e-8, 1.0, frozen_std)

            def _frozen_normalize(x):
                return (x - frozen_mean) / frozen_std

            X_val_norm = np.vstack([_frozen_normalize(x) for x in X_val])
            y_val_arr  = np.array(y_val, dtype=int)

            # ── FILTER: revalidation only uses directional bars (same as training) ─
            signal_mask   = y_val_arr != 0
            n_signals     = int(signal_mask.sum())

            if n_signals < 5:
                print(
                    f"[ASA] {self.symbol}: revalidation skipped — only {n_signals} "
                    f"real signals in window (need 5)."
                )
                return

            X_val_norm    = X_val_norm[signal_mask]
            y_val_arr     = y_val_arr[signal_mask]
            # Evaluate whichever model is currently active.
            # IMPORTANT: the Guardian (_batch_clf) was trained on _batch_normalizer,
            # not self.normalizer (the live Welford which diverges over time).
            # Re-normalise validation samples with _batch_normalizer before scoring
            # the Guardian so the features match its training distribution exactly.
            # The PAC/SGD students use self.normalizer (already applied above).
            live_updates_rv = getattr(self, "_live_updates_since_batch", 0)
            pac_ready_rv    = getattr(self, "_pac_ready", False)
            # Apply same accuracy gate as get_signal — PAC must have cleared 75%
            # rolling accuracy before being considered active in revalidation.
            _pac_log_rv = getattr(self, "_pac_pred_log", deque())
            _min_acc_rv = getattr(self, "STUDENT_MIN_PRED_ACCURACY", 0.75)
            _min_smp_rv = getattr(self, "STUDENT_MIN_PRED_SAMPLES",  50)
            _pac_acc_rv = (len(_pac_log_rv) >= _min_smp_rv and
                           (sum(_pac_log_rv) / len(_pac_log_rv)) >= _min_acc_rv)
            pac_ready_rv = pac_ready_rv and _pac_acc_rv
            if live_updates_rv < 200 or not pac_ready_rv:
                if hasattr(self, "_batch_clf"):
                    if hasattr(self, "_batch_normalizer"):
                        # Re-normalise raw features using the Guardian-specific normalizer
                        X_val_raw   = np.vstack(X_val)   # un-normalised originals
                        bn_mean     = self._batch_normalizer._ema_mean.copy()
                        bn_std      = np.sqrt(self._batch_normalizer.M2 / max(self._batch_normalizer.n - 1, 1))
                        bn_std      = np.where(bn_std < 1e-8, 1.0, bn_std)
                        X_val_gnorm = (X_val_raw - bn_mean) / bn_std
                        X_val_gnorm = X_val_gnorm[signal_mask]
                        preds       = self._batch_clf.predict(X_val_gnorm)
                    else:
                        preds = self._batch_clf.predict(X_val_norm)
                else:
                    preds = self.clf.predict(X_val_norm)
            else:
                preds = self.pac.predict(X_val_norm)
            signal_preds  = preds
            signal_labels = y_val_arr
            val_accuracy      = float(np.mean(signal_preds == signal_labels))
            baseline_accuracy = AutonomousStrategyAgent.HOLDOUT_MIN_ACCURACY   # must match _batch_train_inner gate

            previously_suspended = self._suspended
            live_updates   = getattr(self, "_live_updates_since_batch", 0)
            pac_ready_now  = getattr(self, "_pac_ready", False)
            student_active = live_updates >= 200 and pac_ready_now

            # Determine active phase label for notifications
            if live_updates < 200 or not pac_ready_now:
                active_phase = "ET+GNB+SVM+LR-confluence"
            elif live_updates < 400:
                active_phase = "Guardian+ET+PAC+SVM+LR"
            else:
                active_phase = "PAC+SGD+ET+SVM+LR"

            if val_accuracy <= baseline_accuracy and student_active:
                # Student (PAC/SGD) failed — fall back to Guardian.
                # Score Guardian with _batch_normalizer, not the live self.normalizer.
                if hasattr(self, "_batch_clf"):
                    if hasattr(self, "_batch_normalizer"):
                        bn2      = self._batch_normalizer
                        bn2_mean = bn2._ema_mean.copy()
                        bn2_std  = np.sqrt(bn2.M2 / max(bn2.n - 1, 1))
                        bn2_std  = np.where(bn2_std < 1e-8, 1.0, bn2_std)
                        X_val_gnorm2   = (np.vstack(X_val) - bn2_mean) / bn2_std
                        X_val_gnorm2   = X_val_gnorm2[signal_mask]
                        guardian_preds = self._batch_clf.predict(X_val_gnorm2)
                    else:
                        guardian_preds = self._batch_clf.predict(X_val_norm)
                    guardian_acc   = float(np.mean(guardian_preds == signal_labels))
                    if guardian_acc > baseline_accuracy:
                        # Guardian still reliable — reset to Phase 1.
                        # Also clear any win rate suspension so the Guardian
                        # can immediately start producing signals — a fallback
                        # that silently hits a suspended Guardian is no fallback.
                        self._live_updates_since_batch = 0
                        self._suspended = False
                        if self._guardian_win_rate_suspended:
                            self._guardian_win_rate_suspended = False
                            print(f"[ASA] {self.symbol}: clearing Guardian win rate suspension on Phase 1 fallback.")
                        msg = (
                            f"[ASA] ⚠️➡️🛡️ {self.symbol}: Student degraded "
                            f"(acc={val_accuracy:.1%}) — falling back to Guardian "
                            f"(acc={guardian_acc:.1%}). PAC will retrain from Guardian baseline."
                        )
                        print(msg)
                        send_notification(msg)
                        return
                    else:
                        # Both degraded — suspend and retrain Guardian from scratch
                        self._suspended    = True
                        self.model_ready   = False   # forces update_live into the retrain gate
                        self.force_retrain = True
                        msg = (
                            f"[ASA] ❌ {self.symbol}: ALL models degraded — "
                            f"Student={val_accuracy:.1%} Guardian={guardian_acc:.1%} "
                            f"(baseline={baseline_accuracy:.0%}). "
                            f"Signals suspended. Triggering full batch retrain on 5000-bar dataset."
                        )
                        print(msg)
                        send_notification(msg)
                else:
                    self._suspended    = True
                    self.model_ready   = False   # forces update_live into the retrain gate
                    self.force_retrain = True
                    msg = (
                        f"[ASA] ⚠️ {self.symbol}: Student revalidation FAILED "
                        f"(acc={val_accuracy:.1%}, baseline={baseline_accuracy:.0%}). "
                        f"No Guardian available — triggering full batch retrain."
                    )
                    print(msg)
                    send_notification(msg)

            elif val_accuracy <= baseline_accuracy and not student_active:
                # Guardian degraded during Phase 1 — suspend and retrain from scratch
                self._suspended    = True
                self.model_ready   = False   # forces update_live into the retrain gate
                self.force_retrain = True
                msg = (
                    f"[ASA] ⚠️ {self.symbol}: Guardian revalidation FAILED "
                    f"(acc={val_accuracy:.1%}, baseline={baseline_accuracy:.0%}). "
                    f"Signals suspended. Triggering full batch retrain on 5000-bar dataset."
                )
                print(msg)
                send_notification(msg)
            else:
                if getattr(self, "_suspended_by_degradation", False):
                    print(
                        f"[ASA] ℹ️ {self.symbol}: revalidation PASSED [{active_phase}] but "
                        f"suspension was triggered by low trade win rate — waiting for "
                        f"trade recovery. acc={val_accuracy:.1%} baseline={baseline_accuracy:.0%}"
                    )
                else:
                    self._suspended = False
                    if previously_suspended:
                        msg = (
                            f"[ASA] ✅ {self.symbol}: revalidation PASSED [{active_phase}] — "
                            f"accuracy={val_accuracy:.1%} on {n_signals} real setups "
                            f"(baseline={baseline_accuracy:.0%}). Signals restored."
                        )
                        print(msg)
                        send_notification(msg)
                    else:
                        print(
                            f"[ASA] ✅ {self.symbol}: revalidation OK [{active_phase}] — "
                            f"acc={val_accuracy:.1%} baseline={baseline_accuracy:.0%} "
                            f"({n_signals} real setups)"
                        )

        except Exception as e:
            tb = traceback.format_exc()
            print(f"[ASA REVALIDATION ERROR] {self.symbol}: {e}\n{tb}")
            send_notification(
                f"🔴 [ASA REVALIDATION ERROR] {self.symbol}\n"
                f"{type(e).__name__}: {str(e)[:300]}\n"
                f"Traceback (last line):\n{tb.strip().splitlines()[-1]}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # SIGNAL GENERATION
    # ─────────────────────────────────────────────────────────────────────────

    def get_signal(
        self,
        df_1m: pd.DataFrame,
        df_5m: pd.DataFrame,
        confidence_threshold: float = None,   # None → use self._confidence_threshold
    ) -> tuple:
        """
        Score the most recent 1m bar.

        Returns
        -------
        (direction, confidence, suggested_sl)
            direction    : "bullish" | "bearish" | None
            confidence   : float 0-1
            suggested_sl : float stop price (empirically sized from MAE history)

        While shadow_mode=True the signal is logged but (None, 0.0, None)
        is returned — no trade fires. Flip shadow_mode=False to go live.
        Returns (None, 0.0, None) while the model is suspended due to drift.
        """

        # ── ATOMIC MODEL SNAPSHOT ────────────────────────────────────────
        # Capture all inference-critical references under _model_lock so
        # get_signal never reads a half-swapped state if _batch_train_inner
        # completes its atomic swap mid-inference on a background thread.
        # Local variables are used for the rest of this call — the lock is
        # held for microseconds then released before any CPU-heavy work.
        with self._model_lock:
            _snap_clf            = self.clf
            _snap_pac            = self.pac
            _snap_normalizer     = self.normalizer
            _snap_batch_clf      = getattr(self, '_batch_clf', None)
            _snap_batch_norm     = getattr(self, '_batch_normalizer', None)
            _snap_extra_trees    = getattr(self, '_extra_trees', None)
            _snap_svm            = getattr(self, '_svm',          None)
            _snap_lr             = getattr(self, '_lr',           None)
            _snap_threshold      = self._confidence_threshold
            _snap_model_ready    = self.model_ready
            _snap_suspended      = self._suspended
            # Quality classifiers — snapshotted here so gate_active and clf
            # are always read from the same consistent atomic swap.
            _snap_qclf_bull      = getattr(self, '_quality_clf_bull',  None)
            _snap_qclf_bear      = getattr(self, '_quality_clf_bear',  None)
            _snap_qthr_bull      = getattr(self, '_quality_thr_bull',  0.60)
            _snap_qthr_bear      = getattr(self, '_quality_thr_bear',  0.60)
            _snap_quality_active = getattr(self, '_quality_gate_active', False)

        if not _snap_model_ready or not _snap_normalizer.is_ready:
            return None, 0.0, None
        if _snap_suspended:
            return None, 0.0, None

        thresh = confidence_threshold if confidence_threshold is not None \
                 else _snap_threshold

        # ── DRAWDOWN CONFIDENCE TIGHTENING ───────────────────────────────────────────
        # During drawdown, only highest-conviction setups should fire.
        # Raise confidence threshold linearly as drawdown grows:
        #   0%  DD → thresh unchanged
        #   10% DD → thresh + 0.05
        #   20% DD → thresh + 0.10  (cap at MAX_DD_PENALTY)
        # last_drawdown_pct is cached by AdaptiveVolume._adaptive_mult each
        # trade sizing call — no async balance lookup needed here.
        try:
            _vm       = _get_volume_manager(self.symbol)
            _dd_pct   = _vm.get_drawdown_pct()
            if _dd_pct > 0:
                _MAX_DD       = 0.20                            # 20% drawdown = full penalty
                _MAX_BOOST    = 0.10                            # max thresh raise
                _dd_clamped   = min(_dd_pct / _MAX_DD, 1.0)    # 0→1 as dd 0%→20%
                _thresh_boost = _dd_clamped * _MAX_BOOST
                thresh        = min(thresh + _thresh_boost, 0.95)  # hard ceiling
                if _dd_pct >= 0.05:
                    print(
                        f"[ASA] {self.symbol}: drawdown={_dd_pct:.1%} → "
                        f"thresh raised +{_thresh_boost:.3f} to {thresh:.3f}"
                    )
        except Exception:
            pass   # never block a signal due to threshold tightening failure

        try:
            # ── ATR ENVIRONMENT GATE ─────────────────────────────────────────
            # Block signals when live ATR deviates more than 3× from the median
            # ATR seen during training. This catches post-restart warm-up periods
            # where the rolling ATR hasn't converged yet, and genuine regime
            # shifts where the model was never trained on this volatility level.
            _train_atr_med = getattr(self, "_train_atr_median", None)
            # Hard block: if _train_atr_median was never set (e.g. first cold-start
            # just completed but DB restore hadn't saved it yet), _suggested_sl has
            # no valid ATR to work with and will produce a dangerously tight stop.
            # Blocking signals here is cheaper than a premature stop-out.
            if _train_atr_med is None or not (_train_atr_med > 0) or not np.isfinite(_train_atr_med):
                print(f"[ASA] {self.symbol}: signal blocked — _train_atr_median not set yet. "
                      f"Waiting for cold-start to complete and save ATR baseline.")
                return None, 0.0, None

            if len(df_1m) >= 2:
                _live_atr = float(df_1m["ATR"].iloc[-1]) if "ATR" in df_1m.columns else None  # forming candle already stripped
                if _live_atr is not None and _live_atr > 0:
                    _atr_ratio = _live_atr / _train_atr_med
                    if _atr_ratio > 3.0 or _atr_ratio < 0.33:
                        print(
                            f"[ASA] {self.symbol}: ATR gate blocked signal — "
                            f"live ATR={_live_atr:.5f} is {_atr_ratio:.2f}x training median={_train_atr_med:.5f}"
                        )
                        return None, 0.0, None

            feats = self._build_features(df_1m, df_5m, len(df_1m) - 1)
            if feats is None:
                return None, 0.0, None

            x_arr = np.array([feats.get(f, 0.0) for f in self.FEATURE_NAMES], dtype=float)
            # Inject current regime posteriors — updated by _decode_hmm_posteriors
            # in update_live this same bar so always reflects the latest reading.
            hmm_indices = self._get_hmm_feature_indices()
            x_arr[hmm_indices] = self._hmm_posteriors
            if np.any(np.isnan(x_arr)) or np.any(np.isinf(x_arr)):
                return None, 0.0, None

            x_norm = self.normalizer.normalize(x_arr)

            # Guardian uses its own normalizer (_batch_normalizer), not the live
            # self.normalizer which drifts as students adapt. Pre-compute it once
            # so all Guardian prediction sites use the correct scaling.
            if _snap_batch_norm is not None:
                bn = _snap_batch_norm
                bn_mean  = bn._ema_mean
                bn_std   = np.sqrt(bn.M2 / max(bn.n - 1, 1))
                bn_std   = np.where(bn_std < 1e-8, 1.0, bn_std)
                x_gnorm  = (x_arr - bn_mean) / bn_std
            else:
                x_gnorm  = x_norm   # fallback: use live normalizer (startup only)

            # ── THREE-PHASE ENSEMBLE SIGNAL ──────────────────────────────────
            # Phase 1 (0-200 updates)   : ExtraTrees PRIMARY + GaussianNB confluence
            #                             ET fires the signal; GNB must agree on
            #                             direction before entry is allowed.
            #                             Confidence = ET probability only (not averaged).
            #                             Falls back to Guardian alone if ET not yet trained.
            # Phase 2 (200-400 updates) : Guardian + ET + PAC must all AGREE
            # Phase 3 (400+ updates)    : PAC + SGD + ET must all AGREE
            # Agreement = all active models predict same direction
            # Disagreement = no signal (market ambiguous — sit out)

            live_updates = getattr(self, "_live_updates_since_batch", 0)
            has_guardian = hasattr(self, "_batch_clf")
            pac_ready    = getattr(self, "_pac_ready", False)

            # ── STUDENT ACCURACY GATE ─────────────────────────────────────────
            # PAC and SGD must independently clear 75% rolling prediction accuracy
            # (same bar as Guardian holdout gate) before getting Phase 2/3 rights.
            # Until the gate passes, the phase falls back to the previous level.
            _min_acc     = getattr(self, "STUDENT_MIN_PRED_ACCURACY", 0.75)
            _min_samples = getattr(self, "STUDENT_MIN_PRED_SAMPLES",  50)

            _pac_pred_log = getattr(self, "_pac_pred_log", deque())
            _sgd_pred_log = getattr(self, "_sgd_pred_log", deque())

            _pac_acc_ok = (
                len(_pac_pred_log) >= _min_samples and
                (sum(_pac_pred_log) / len(_pac_pred_log)) >= _min_acc
            )
            _sgd_acc_ok = (
                len(_sgd_pred_log) >= _min_samples and
                (sum(_sgd_pred_log) / len(_sgd_pred_log)) >= _min_acc
            )

            # Override pac_ready — PAC must also clear accuracy gate
            pac_ready = pac_ready and _pac_acc_ok

            # ── HMM REGIME GATE ───────────────────────────────────────────────
            # Block signals in regimes where live win rate has fallen below
            # REGIME_WIN_FLOOR (50%), based on REGIME_MIN_TRADES (30) real
            # closed trades per regime. Gate stays open while still learning.
            _regime_allowed, _regime_reason = self._regime_gate_allows()
            if not _regime_allowed:
                print(
                    f"[REGIME GATE] {self.symbol}: signal blocked — {_regime_reason}"
                )
                return None, 0.0, None

            def _get_proba(clf, x):
                """Return (bear_p, bull_p) from any classifier.
                All classifiers use predict_proba (log_loss or modified_huber).
                Returns (0.5, 0.5) on NotFittedError or any failure."""
                try:
                    p = clf.predict_proba(x.reshape(1, -1))[0]
                    return float(p[0]), float(p[1])
                except Exception:
                    return 0.5, 0.5

            has_extra_trees = _snap_extra_trees is not None
            has_svm         = _snap_svm is not None
            has_lr          = _snap_lr  is not None

            if live_updates < 200 or not pac_ready:
                # ── Phase 1: ExtraTrees PRIMARY + GaussianNB CONFLUENCE ───────
                # ExtraTrees (tree model) is the primary signal generator — it
                # learns feature combinations and interaction patterns from the
                # batch training data.  GaussianNB (Guardian) acts as a confluence
                # filter: ET must fire first, then GNB must agree on the same
                # direction before an entry is allowed.
                #
                # Entry logic:
                #   1. ExtraTrees probability must exceed the confidence threshold
                #      (calibrated on ET holdout probabilities) and dominate
                #      (>= 1.5× the opposite side) — this is the primary trigger.
                #   2. GaussianNB must predict the SAME direction (confluence gate).
                #      Only direction matters — GNB magnitude does not dilute ET.
                #      Disagreement = no signal.
                #   3. Final confidence = ExtraTrees probability only.
                #
                # Fallback: if ExtraTrees is not yet trained (first batch still
                # incomplete) fall back to Guardian (GaussianNB) alone so the bot
                # is never permanently silenced during cold-start.
                if not has_guardian:
                    return None, 0.0, None
                # Win rate suspension — evaluate silently for shadow probes.
                # ET must be present — shadow probes require the same ET+GNB gate
                # as real signals. GNB alone is not a valid signal source.
                if self._guardian_win_rate_suspended:
                    try:
                        if has_extra_trees and has_svm and has_lr:
                            et_bear_s,  et_bull_s  = _get_proba(_snap_extra_trees, x_gnorm)
                            g_bear_s,   g_bull_s   = _get_proba(_snap_batch_clf,   x_gnorm)
                            svm_bear_s, svm_bull_s = _get_proba(_snap_svm,         x_gnorm)
                            lr_bear_s,  lr_bull_s  = _get_proba(_snap_lr,          x_gnorm)
                            shadow_dir = None
                            # All four must agree — same condition as real signals
                            _et_bull_s  = et_bull_s  > et_bear_s
                            _g_bull_s   = g_bull_s   > g_bear_s
                            _svm_bull_s = svm_bull_s > svm_bear_s
                            _lr_bull_s  = lr_bull_s  > lr_bear_s
                            if _et_bull_s == _g_bull_s == _svm_bull_s == _lr_bull_s:
                                if et_bull_s >= self._confidence_threshold and et_bull_s >= et_bear_s * 1.5:
                                    shadow_dir = "bullish"
                                elif et_bear_s >= self._confidence_threshold and et_bear_s >= et_bull_s * 1.5:
                                    shadow_dir = "bearish"
                        if shadow_dir is not None:
                            atr_val = float(df_1m["ATR"].iloc[-2]) if "ATR" in df_1m.columns else 0.0
                            # Use iloc[-2] (last confirmed closed bar) for entry_close and ATR.
                            # iloc[-1] is the still-forming candle whose close changes tick-by-tick,
                            # making the MAE/MFE measurement in _resolve_guardian_shadow_probes wrong.
                            confirmed_close = float(df_1m["close"].iloc[-2])
                            self._guardian_shadow_probes.append({
                                "dir":            shadow_dir,
                                "bar_idx":        len(df_1m) - 1,
                                "entry_close":    confirmed_close,
                                "atr":            atr_val,
                                "ts":             tm.time(),
                            })
                    except Exception:
                        pass
                    return None, 0.0, None

                if not has_extra_trees or not has_svm or not has_lr:
                    # All four models required — ET, GNB, SVM, LR must all be present.
                    return None, 0.0, None

                # ── PRIMARY: ExtraTrees fires the signal ──────────────────────
                et_bear, et_bull = _get_proba(_snap_extra_trees, x_gnorm)

                # ── CONFLUENCE: GaussianNB must agree on direction ─────────────
                g_bear, g_bull = _get_proba(_snap_batch_clf, x_gnorm)
                if (et_bull > et_bear) != (g_bull > g_bear):
                    return None, 0.0, None  # ET vs GNB disagree — no entry

                # ── CONFLUENCE: SVM must agree on direction ───────────────────
                svm_bear, svm_bull = _get_proba(_snap_svm, x_gnorm)
                if (et_bull > et_bear) != (svm_bull > svm_bear):
                    return None, 0.0, None  # ET vs SVM disagree — no entry

                # ── CONFLUENCE: LR must agree on direction ────────────────────
                lr_bear, lr_bull = _get_proba(_snap_lr, x_gnorm)
                if (et_bull > et_bear) != (lr_bull > lr_bear):
                    return None, 0.0, None  # ET vs LR disagree — no entry

                # Confidence driven by ExtraTrees (primary model) only.
                # GNB, SVM, and LR have gated the signal; their magnitudes do not dilute ET.
                bull_p = et_bull
                bear_p = et_bear
                phase  = "ET+GNB+SVM+LR-confluence"

            elif live_updates < 400:
                # ── Phase 2: Guardian + ExtraTrees + PAC must all agree ────────
                # Four-way agreement — all four must point same dir.
                # Guardian contributes calibrated batch probability.
                # ExtraTrees contributes feature-interaction patterns.
                # PAC contributes live-adapted online learning.
                # Any disagreement = no signal.
                #
                # Two additional gates before PAC gets authority:
                #   1. STUDENT_MIN_TRADES_PHASE2 real closed trades — PAC must have
                #      been observed on enough live outcomes before it can co-govern.
                #   2. _student_p2_suspended — if win rate fell below 65%, fall
                #      back to Phase 1 (ET+GNB) until it recovers above 75%.
                _p2_trade_count = getattr(self, "_student_p2_trade_count", 0)
                _p2_suspended   = getattr(self, "_student_p2_suspended", False)
                _p2_unlocked    = (_p2_trade_count >= self.STUDENT_MIN_TRADES_PHASE2
                                   and not _p2_suspended
                                   and _pac_acc_ok)   # PAC must clear 75% accuracy gate

                if not has_guardian or not pac_ready or not _p2_unlocked:
                    # Fall back to Phase 1 (ET+GNB+SVM+LR) — PAC not yet trusted.
                    # All four batch models must be present.
                    if not has_extra_trees or not has_svm or not has_lr:
                        return None, 0.0, None
                    et_bear_fb,  et_bull_fb  = _get_proba(_snap_extra_trees, x_gnorm)
                    g_bear_fb,   g_bull_fb   = _get_proba(_snap_batch_clf,   x_gnorm)
                    svm_bear_fb, svm_bull_fb = _get_proba(_snap_svm,         x_gnorm)
                    lr_bear_fb,  lr_bull_fb  = _get_proba(_snap_lr,          x_gnorm)
                    et_dir_fb  = et_bull_fb  > et_bear_fb
                    g_dir_fb   = g_bull_fb   > g_bear_fb
                    svm_dir_fb = svm_bull_fb > svm_bear_fb
                    lr_dir_fb  = lr_bull_fb  > lr_bear_fb
                    if not (et_dir_fb == g_dir_fb == svm_dir_fb == lr_dir_fb):
                        return None, 0.0, None
                    bull_p = et_bull_fb
                    bear_p = et_bear_fb
                    phase  = "ET+GNB+SVM+LR-P2fallback"
                else:
                    g_bear, g_bull = _get_proba(_snap_batch_clf, x_gnorm)
                    p_bear, p_bull = _get_proba(_snap_pac, x_norm)

                    if has_extra_trees and has_svm and has_lr:
                        et_bear,  et_bull  = _get_proba(_snap_extra_trees, x_gnorm)
                        svm_bear, svm_bull = _get_proba(_snap_svm,         x_gnorm)
                        lr_bear,  lr_bull  = _get_proba(_snap_lr,          x_gnorm)
                        # All five must agree on direction — GNB, ET, PAC, SVM, LR
                        g_dir   = g_bull   > g_bear
                        et_dir  = et_bull  > et_bear
                        p_dir   = p_bull   > p_bear
                        svm_dir = svm_bull > svm_bear
                        lr_dir  = lr_bull  > lr_bear
                        if not (g_dir == et_dir == p_dir == svm_dir == lr_dir):
                            return None, 0.0, None  # any disagreement = no signal
                        # Confidence: ET probability only (frozen batch space).
                        # GNB, PAC, SVM, and LR have gated direction above — their job is done.
                        # ET and GNB are both in the same frozen normalizer space (x_gnorm)
                        # and are directly comparable. PAC lives in the live normalizer
                        # space (x_norm) — mixing its probability magnitude with the
                        # frozen-space models produces a misleading confidence score.
                        # Both ET and GNB must individually clear thresh before a signal fires.
                        if g_bull > g_bear and g_bull < thresh:
                            return None, 0.0, None  # GNB not confident enough
                        if g_bear > g_bull and g_bear < thresh:
                            return None, 0.0, None  # GNB not confident enough
                        bull_p = et_bull
                        bear_p = et_bear
                        phase  = "Guardian+ET+PAC+SVM+LR"
                    else:
                        # All batch models required — no signal without ET+SVM+LR.
                        return None, 0.0, None

            else:
                # ── Phase 3 (400+ updates): PAC + SGD + ExtraTrees must agree ──
                # ExtraTrees (frozen batch model) remains a valuable contributor
                # even in Phase 3 — it captures feature interactions the online
                # learners cannot easily re-learn, and provides a stable anchor
                # against sudden online drift.
                #
                # Two additional gates before PAC+SGD govern alone:
                #   1. STUDENT_MIN_TRADES_PHASE3 real closed trades — both children
                #      must have enough live outcome history before full authority.
                #   2. _student_p3_suspended — if win rate fell below 65%, fall
                #      back to Phase 2 (if unlocked) or Phase 1 (ET+GNB).
                _p3_trade_count = getattr(self, "_student_p3_trade_count", 0)
                _p3_suspended   = getattr(self, "_student_p3_suspended", False)
                _p3_unlocked    = (_p3_trade_count >= self.STUDENT_MIN_TRADES_PHASE3
                                   and not _p3_suspended
                                   and _sgd_acc_ok)   # SGD must clear 75% accuracy gate
                _p2_trade_count = getattr(self, "_student_p2_trade_count", 0)
                _p2_suspended   = getattr(self, "_student_p2_suspended", False)
                _p2_unlocked    = (_p2_trade_count >= self.STUDENT_MIN_TRADES_PHASE2
                                   and not _p2_suspended
                                   and _pac_acc_ok)   # PAC must clear 75% accuracy gate

                if not _p3_unlocked:
                    # Fall back: try Phase 2 first, then Phase 1
                    if _p2_unlocked and has_guardian and pac_ready:
                        g_bear_fb, g_bull_fb = _get_proba(_snap_batch_clf, x_gnorm)
                        p_bear_fb, p_bull_fb = _get_proba(_snap_pac, x_norm)
                        if has_extra_trees and has_svm and has_lr:
                            et_bear_fb,  et_bull_fb  = _get_proba(_snap_extra_trees, x_gnorm)
                            svm_bear_fb, svm_bull_fb = _get_proba(_snap_svm,         x_gnorm)
                            lr_bear_fb,  lr_bull_fb  = _get_proba(_snap_lr,          x_gnorm)
                            g_dir_fb   = g_bull_fb   > g_bear_fb
                            et_dir_fb  = et_bull_fb  > et_bear_fb
                            p_dir_fb   = p_bull_fb   > p_bear_fb
                            svm_dir_fb = svm_bull_fb > svm_bear_fb
                            lr_dir_fb  = lr_bull_fb  > lr_bear_fb
                            if not (g_dir_fb == et_dir_fb == p_dir_fb == svm_dir_fb == lr_dir_fb):
                                return None, 0.0, None
                            if g_bull_fb > g_bear_fb and g_bull_fb < thresh:
                                return None, 0.0, None
                            if g_bear_fb > g_bull_fb and g_bear_fb < thresh:
                                return None, 0.0, None
                            bull_p = et_bull_fb
                            bear_p = et_bear_fb
                            phase  = "Guardian+ET+PAC+SVM+LR-P3fallback"
                        else:
                            # All batch models required — no signal without ET+SVM+LR.
                            return None, 0.0, None
                    else:
                        # Fall all the way back to Phase 1.
                        # All four batch models must be present.
                        if not has_extra_trees or not has_guardian or not has_svm or not has_lr:
                            return None, 0.0, None
                        et_bear_fb,  et_bull_fb  = _get_proba(_snap_extra_trees, x_gnorm)
                        g_bear_fb,   g_bull_fb   = _get_proba(_snap_batch_clf,   x_gnorm)
                        svm_bear_fb, svm_bull_fb = _get_proba(_snap_svm,         x_gnorm)
                        lr_bear_fb,  lr_bull_fb  = _get_proba(_snap_lr,          x_gnorm)
                        et_dir_fb  = et_bull_fb  > et_bear_fb
                        g_dir_fb   = g_bull_fb   > g_bear_fb
                        svm_dir_fb = svm_bull_fb > svm_bear_fb
                        lr_dir_fb  = lr_bull_fb  > lr_bear_fb
                        if not (et_dir_fb == g_dir_fb == svm_dir_fb == lr_dir_fb):
                            return None, 0.0, None
                        bull_p = et_bull_fb
                        bear_p = et_bear_fb
                        phase  = "ET+GNB+SVM+LR-P3fallback"

                    # Apply dominance check now for fallback paths and continue
                    # through the normal flow — do NOT return early here.
                    # The quality gate, shadow mode, and signal logging below
                    # must still execute for fallback signals.
                    if bull_p >= thresh and bull_p >= bear_p * 1.5:
                        direction  = "bullish"
                        confidence = float(bull_p)
                        sl         = self._suggested_sl(df_1m, direction)
                    elif bear_p >= thresh and bear_p >= bull_p * 1.5:
                        direction  = "bearish"
                        confidence = float(bear_p)
                        sl         = self._suggested_sl(df_1m, direction)
                    else:
                        return None, 0.0, None
                    # Fall through to quality gate + signal logging below

                p_bear, p_bull = _get_proba(_snap_pac, x_norm)
                s_bear, s_bull = _get_proba(_snap_clf, x_norm)
                if (p_bull > p_bear) != (s_bull > s_bear):
                    return None, 0.0, None  # PAC vs SGD disagreement

                if has_extra_trees and has_svm and has_lr:
                    et_bear,  et_bull  = _get_proba(_snap_extra_trees, x_gnorm)
                    svm_bear, svm_bull = _get_proba(_snap_svm,         x_gnorm)
                    lr_bear,  lr_bull  = _get_proba(_snap_lr,          x_gnorm)
                    # All five must agree on direction — PAC, SGD, ET, SVM, LR
                    p_dir   = p_bull   > p_bear
                    s_dir   = s_bull   > s_bear
                    et_dir  = et_bull  > et_bear
                    svm_dir = svm_bull > svm_bear
                    lr_dir  = lr_bull  > lr_bear
                    if not (p_dir == s_dir == et_dir == svm_dir == lr_dir):
                        return None, 0.0, None
                    # Confidence: average only PAC and SGD — they both use x_norm
                    # (live normalizer space) and produce directly comparable probabilities.
                    # ET, SVM, and LR use x_gnorm (batch normalizer space) — mixing probability
                    # magnitudes across different normalizer spaces inflates or deflates
                    # the confidence score unpredictably. ET+SVM+LR gate direction; PAC+SGD own the score.
                    bull_p = (p_bull + s_bull) / 2.0
                    bear_p = (p_bear + s_bear) / 2.0
                    phase  = "PAC+SGD+ET+SVM+LR"
                else:
                    # All batch models required — no signal without ET+SVM+LR.
                    return None, 0.0, None


            direction  = None
            confidence = 0.0
            sl         = None

            # Dominance check: winning probability must be at least 1.5x the
            # losing side. Aggressive posture — fires on clear directional edge
            # without requiring extreme dominance. Precision is enforced downstream
            # by the quality classifier gate, not by probability ratio alone.
            if bull_p >= thresh and bull_p >= bear_p * 1.5:
                direction  = "bullish"
                confidence = bull_p
                sl         = self._suggested_sl(df_1m, "bullish")

            elif bear_p >= thresh and bear_p >= bull_p * 1.5:
                direction  = "bearish"
                confidence = bear_p
                sl         = self._suggested_sl(df_1m, "bearish")

            if direction is not None:
                # ── FEATURE CONSISTENCY AUDIT ────────────────────────────────
                # All 11 signed directional features must reach CONSISTENCY_MIN_RATIO
                # agreement before the quality gate is even consulted.
                # This breaks the echo chamber — ET, GNB, and SVM can all agree
                # confidently on a fragmented narrative because they share the same
                # training data. The audit is objective and model-independent.
                _cons_passed, _cons_score, _cons_ratio, _cons_reason = \
                    self._audit_feature_consistency(feats, direction)

                _cons_icon = "✅" if _cons_passed else "🚫"
                _cons_score_icon = "✅" if _cons_passed else "❌"
                _cons_msg = (
                    f"{_cons_icon} [ASA] {self.symbol} — Consistency Audit\n"
                    f"━━━━━━━━━━━━━━━━━\n"
                    f"Direction : {direction}\n"
                    f"Score     : {_cons_score}/11  ({_cons_ratio:.0%}) {_cons_score_icon}\n"
                    f"Threshold : {self.CONSISTENCY_MIN_RATIO:.0%} "
                    f"({int(self.CONSISTENCY_MIN_RATIO * 11) + 1}/11 needed)\n"
                    f"Result    : {_cons_reason}"
                )
                print(f"[ASA] {self.symbol}: consistency audit — {_cons_reason} | dir={direction}")
                send_notification(_cons_msg)

                if not _cons_passed:
                    return None, 0.0, None

                # ── QUALITY CLASSIFIER GATE ──────────────────────────────────
                # Separate bull/bear classifiers trained on HIGH vs LOW quality tiers.
                # HIGH = top 33% reward (clean move), LOW = bottom 33% (choppy).
                # Three-layer gate:
                #   Layer 1 — holdout accuracy >= QUALITY_MIN_ACCURACY (75%)
                #   Layer 2 — passed at training time (accuracy gate)
                #   Layer 3 — shadow_trades >= QUALITY_MIN_SHADOW per direction
                # Until gate 3 passes, classifier runs in shadow — logs P(HIGH) but
                # does not block. Once active, P(HIGH) < threshold = signal skipped.
                _snap_qclf      = _snap_qclf_bull if direction == "bullish" else _snap_qclf_bear
                _quality_thr    = _snap_qthr_bull  if direction == "bullish" else _snap_qthr_bear
                _quality_active = _snap_quality_active
                _quality_score  = None

                if _snap_qclf is not None:
                    try:
                        # Quality classifiers are trained with _batch_normalizer
                        # (train_normalizer snapshot from batch train). Using x_gnorm
                        # (already normalised via _batch_normalizer in the ET/GNB path)
                        # is correct — both models share the same normalizer space.
                        # This is asserted explicitly: if _snap_batch_norm is None,
                        # we fall back to x_norm (live normalizer) with a warning so
                        # the bot never silently feeds out-of-distribution input.
                        if _snap_batch_norm is not None:
                            x_q = np.array([x_gnorm], dtype=float)
                        else:
                            x_q = np.array([x_norm], dtype=float)
                            print(f"[ASA] {self.symbol}: quality clf WARNING — _batch_normalizer missing, using live normalizer fallback")
                        q_proba   = _snap_qclf.predict_proba(x_q)
                        high_idx  = list(_snap_qclf.classes_).index(1)
                        _quality_score = float(q_proba[0, high_idx])
                    except Exception as _qe:
                        print(f"[ASA] {self.symbol}: quality clf predict error — {_qe}")
                        _quality_score = None

                    if _quality_active:
                        if _quality_score is not None and _quality_score < _quality_thr:
                            print(
                                f"[ASA] {self.symbol}: signal BLOCKED by quality clf "
                                f"(P(HIGH)={_quality_score:.3f} < {_quality_thr:.2f} "
                                f"dir={direction})"
                            )
                            return None, 0.0, None
                    # Shadow mode: counter advances in record_trade_result on close

                entry = {
                    "ts":            str(df_1m.index[-1]),
                    "dir":           direction,
                    "conf":          round(confidence, 4),
                    "sl":            round(sl, 5) if sl else None,
                    "live":          not self.shadow_mode,
                    "phase":         phase,
                    "quality_score": round(_quality_score, 4) if _quality_score is not None else None,
                }
                self.shadow_log.append(entry)
                if self.shadow_mode:
                    return None, 0.0, None   # log but don't execute
                return direction, confidence, sl

            return None, 0.0, None

        except Exception as e:
            send_notification(f"[ASA SIGNAL ERROR] {self.symbol}: {e}")
            traceback.print_exc()
            return None, 0.0, None

    def _audit_feature_consistency(self, feats: dict, direction: str) -> tuple:
        """
        Audits the raw feature dictionary for internal narrative alignment
        across all 11 signed directional features before the classifiers are
        permitted to act.

        The 11 features are the only features in FEATURE_NAMES that carry an
        explicit sign with respect to trade direction. All other features are
        regime / volatility context that ET, GNB, and SVM have already priced
        in via their training weights — auditing those here would be redundant.

        Scoring:
          Each feature gets +1 if its sign agrees with the signal direction.
          score / 11 = consistency_ratio.
          CONSISTENCY_MIN_RATIO (default 0.66 = 7/11) must be reached or the
          signal is vetoed regardless of what the ensemble models voted.

        Returns (passed: bool, score: int, ratio: float, reason: str).
        """
        sign = 1.0 if direction == "bullish" else -1.0

        votes = {
            "5m_di_spread":           feats.get("5m_di_spread",           0.0),
            "5m_price_slope_fast":    feats.get("5m_price_slope_fast",    0.0),
            "5m_momentum_3":          feats.get("5m_momentum_3",          0.0),
            "ctx_structural_bias":    feats.get("ctx_structural_bias",    0.0),
            "5m_price_rsi_agreement": feats.get("5m_price_rsi_agreement", 0.0),
            "1m_di_spread":           feats.get("1m_di_spread",           0.0),
            "1m_price_slope_fast":    feats.get("1m_price_slope_fast",    0.0),
            "1m_momentum_3":          feats.get("1m_momentum_3",          0.0),
            "1m_rsi_dev":             feats.get("1m_rsi_dev",             0.0),
            "1m_candle_run":          feats.get("1m_candle_run",          0.0),
            "tf_rsi_spread":          feats.get("tf_rsi_spread",          0.0),
        }

        score     = sum(1 for v in votes.values() if v * sign > 0)
        n_total   = len(votes)
        ratio     = score / n_total

        passed = ratio >= self.CONSISTENCY_MIN_RATIO
        reason = (
            f"Aligned ({score}/{n_total})"
            if passed else
            f"Fragmented ({score}/{n_total} — need {int(self.CONSISTENCY_MIN_RATIO * n_total) + 1})"
        )
        return passed, score, ratio, reason

    def _suggested_sl(self, df_1m: pd.DataFrame, direction: str) -> float:
        """
        Stop level = _tuned_mae × ATR + 0.15 ATR buffer.

        _tuned_mae is the auto-tuner's symbol-specific MAE (between 0.2 and 0.6 ATR).
        This boundary is not a heuristic — it is the exact threshold used during
        training to define a valid setup. A bar was labelled bull/bear only if price
        never crossed _tuned_mae ATR against the trade before reaching its target.
        If price crosses that level in live trading, the setup has failed by the
        same definition the model was trained on. That is where the stop belongs.

        The 0.15 ATR buffer gives the position a small amount of room for spread
        and slippage without moving the conceptual invalidation point.

        Uses iloc[-2] (last confirmed closed bar) for both ATR and close — the
        forming candle's values can spike mid-candle, skewing the stop distance.

        Fallback: if ATR is unavailable, NaN, zero, or the data window is too
        short (e.g. fresh restart before enough bars accumulate), the stop falls
        back to 0.75% of price — ensuring a reasonable stop is always produced.
        """
        if len(df_1m) < 2:
            return None

        # df_1m already has forming candle stripped by check_trade_signal (iloc[:-1])
        # so iloc[-1] is the last closed candle — no need to go back an extra bar.
        close = float(df_1m["close"].iloc[-1])

        # ── ATR: use training median, not live ATR ────────────────────────────
        # The model labels were defined as:
        #   "price never exceeded _tuned_mae × ATR against the trade"
        # where ATR was the per-bar rolling value at each TRAINING BAR.
        # _train_atr_median is the median of those values — the natural unit
        # _tuned_mae was calibrated in.  Using live ATR breaks that contract:
        #
        #   • Spike bar   → live ATR inflates → SL widens to 2-3× expected
        #                   (root cause of the 15.75-pt stop on Vol 75 1s)
        #   • Low-vol bar → live ATR shrinks → SL narrows below normal noise,
        #                   stopping out setups the model expected to survive
        #
        # Fallback chain:
        #   1. _train_atr_median — primary; locked to training regime
        #   2. 21-bar median of live ATR — acceptable proxy before first save
        #   3. 0.75% of price  — cold-start last resort
        _train_atr = getattr(self, "_train_atr_median", None)
        try:
            if _train_atr is not None and _train_atr > 0 and np.isfinite(_train_atr):
                atr = float(_train_atr)   # primary: consistent with training
            else:
                # Fallback: median of last 21 live bars — stable proxy
                atr_window = df_1m["ATR"].iloc[-21:].dropna() if len(df_1m) >= 21 else df_1m["ATR"].dropna()
                if atr_window.empty:
                    raise ValueError("ATR column empty")
                atr = float(atr_window.median())
                print(f"[ASA] {self.symbol}: _train_atr_median not set — using live ATR median fallback ({atr:.5f})")

            if not (atr > 0) or not np.isfinite(atr):
                raise ValueError(f"ATR invalid: {atr}")

        except Exception:
            atr = close * 0.0075   # last resort: 0.75% of price
            print(f"[ASA] {self.symbol}: ATR unavailable in _suggested_sl — using 0.75% of price fallback ({atr:.5f})")

        _tuned_mae = getattr(self, "_tuned_mae", AutonomousStrategyAgent.LABEL_MAX_MAE)
        stop_dist  = _tuned_mae * atr
        buffer     = atr * 0.15   # 0.15 ATR buffer — same unit as training

        if direction == "bullish":
            return close - stop_dist - buffer
        return close + stop_dist + buffer

    # ─────────────────────────────────────────────────────────────────────────
    # GUARDIAN WIN RATE CHECK
    # Called from SniperMomentumChecker.record_trade_result() whenever a
    # trade that was opened by an ASA [Guardian] signal closes. Tracks real
    # monetary outcomes (win/loss) in a rolling window and suspends the
    # Guardian independently of the candle-based revalidation cycle when
    # its live win rate falls below the configured floor.
    # ─────────────────────────────────────────────────────────────────────────
    def record_guardian_outcome(self, direction: str, profit_pct: float) -> None:
        """
        Record the outcome of a closed ASA Guardian-phase trade.

        Parameters
        ----------
        direction  : "bullish" or "bearish" — the direction the Guardian predicted.
        profit_pct : signed P&L fraction (+ve = win, -ve or 0 = loss).
        """
        win = profit_pct > 0
        self._guardian_trade_log.append({"dir": direction, "win": win, "ts": tm.time()})
        self._check_guardian_win_rate()

    def _check_guardian_win_rate(self) -> None:
        """
        Evaluate the rolling win rate of Guardian-phase trades.

        Two-layer recovery mechanism
        ----------------------------
        1. Shadow probing (performance-based): while suspended, get_signal()
           still evaluates the Guardian internally and queues predictions into
           _guardian_shadow_probes. update_live() resolves each probe against
           actual price movement once the forward window closes, feeding virtual
           wins/losses back here — so recovery is driven by real signal quality.

        2. Time-based decay (safety-net): entries older than
           GUARDIAN_DECAY_WINDOW_HOURS are excluded from the win rate window.
           Old losses age out even when shadow probing produces little data
           (low signal frequency), preventing permanent lock.

        Suspension logic
        ----------------
        • Requires GUARDIAN_WIN_RATE_MIN_TRADES recent (non-decayed) entries
          before acting — avoids false alarms on tiny samples.
        • Suspends when win_rate < GUARDIAN_WIN_RATE_MIN (65%).
        • Unsuspends when win_rate >= GUARDIAN_WIN_RATE_RESUME (75%).
          Hysteresis band prevents rapid flip-flopping.
        • State transitions send a Telegram notification.
        """
        now      = tm.time()
        cutoff   = now - self.GUARDIAN_DECAY_WINDOW_HOURS * 3600.0
        # Only consider entries within the decay window
        log      = [t for t in self._guardian_trade_log if t.get("ts", 0) >= cutoff]

        # Need at least GUARDIAN_WIN_RATE_WINDOW trades for a meaningful window.
        # GUARDIAN_WIN_RATE_MIN_TRADES is only the floor to unsuspend a previously
        # suspended Guardian — it must not trigger suspension on a thin sample.
        # Both conditions must be met before suspension can fire.
        min_for_check = max(self.GUARDIAN_WIN_RATE_MIN_TRADES, self.GUARDIAN_WIN_RATE_WINDOW)

        if len(log) < min_for_check:
            # If decay has thinned the log below the minimum, we cannot reliably
            # assess the Guardian — unsuspend it so it can start generating fresh
            # data rather than staying frozen on stale evidence.
            if self._guardian_win_rate_suspended and len(log) < self.GUARDIAN_WIN_RATE_MIN_TRADES:
                self._guardian_win_rate_suspended = False
                msg = (
                    f"✅ [ASA Guardian] {self.symbol}: win rate window thinned by decay "
                    f"({len(log)} recent entries < min={self.GUARDIAN_WIN_RATE_MIN_TRADES}). "
                    f"Guardian unsuspended — insufficient recent evidence to maintain suspension."
                )
                print(msg)
                send_notification(msg)
            return

        window   = log[-self.GUARDIAN_WIN_RATE_WINDOW:]
        wins     = sum(1 for t in window if t["win"])
        win_rate = wins / len(window)

        currently_suspended = self._guardian_win_rate_suspended

        if not currently_suspended and win_rate < self.GUARDIAN_WIN_RATE_MIN:
            self._guardian_win_rate_suspended = True
            msg = (
                f"⚠️ [ASA Guardian] {self.symbol}: win rate check FAILED — "
                f"win_rate={win_rate:.0%} over last {len(window)} trades "
                f"(floor={self.GUARDIAN_WIN_RATE_MIN:.0%}). "
                f"Guardian suspended. Shadow probing active for recovery. "
                f"PAC/SGD students unaffected."
            )
            print(msg)
            send_notification(msg)

        elif currently_suspended and win_rate >= self.GUARDIAN_WIN_RATE_RESUME:
            self._guardian_win_rate_suspended = False
            msg = (
                f"✅ [ASA Guardian] {self.symbol}: win rate RECOVERED — "
                f"win_rate={win_rate:.0%} over last {len(window)} trades "
                f"(resume threshold={self.GUARDIAN_WIN_RATE_RESUME:.0%}). "
                f"Guardian unsuspended."
            )
            print(msg)
            send_notification(msg)

        else:
            status = "SUSPENDED" if currently_suspended else "OK"
            print(
                f"[ASA Guardian WR] {self.symbol}: win_rate={win_rate:.0%} "
                f"({wins}/{len(window)}) decay_window={len(log)} — status={status}"
            )


    def record_student_outcome(self, phase: int, direction: str, profit_pct: float) -> None:
        """
        Record the outcome of a closed Phase 2 or Phase 3 student trade.

        Parameters
        ----------
        phase      : 2 or 3 — which phase fired the signal.
        direction  : "bullish" or "bearish".
        profit_pct : signed P&L fraction (+ve = win, -ve or 0 = loss).
        """
        win   = profit_pct > 0
        entry = {"dir": direction, "win": win, "ts": tm.time()}
        if phase == 2:
            self._student_p2_trade_count += 1
            self._student_trade_log_p2.append(entry)
            self._check_student_win_rate(phase=2)
        elif phase == 3:
            self._student_p3_trade_count += 1
            self._student_trade_log_p3.append(entry)
            self._check_student_win_rate(phase=3)

    def _check_student_win_rate(self, phase: int) -> None:
        """
        Evaluate the rolling win rate of student-phase (Phase 2 or 3) trades.
        Mirrors _check_guardian_win_rate exactly.

        Suspension logic
        ----------------
        • Requires STUDENT_WIN_RATE_MIN_TRADES recent (non-decayed) entries
          before acting — avoids false alarms on tiny samples.
        • Suspends when win_rate < STUDENT_WIN_RATE_MIN (65%).
        • Unsuspends when win_rate >= STUDENT_WIN_RATE_RESUME (75%).
        • Suspended phase falls back to Phase 1 (ET + GaussianNB) in get_signal().
        """
        now    = tm.time()
        cutoff = now - self.STUDENT_DECAY_WINDOW_HOURS * 3600.0

        if phase == 2:
            log        = [t for t in self._student_trade_log_p2 if t.get("ts", 0) >= cutoff]
            suspended  = self._student_p2_suspended
            phase_name = "Phase 2 (Guardian+ET+PAC+SVM+LR)"
        else:
            log        = [t for t in self._student_trade_log_p3 if t.get("ts", 0) >= cutoff]
            suspended  = self._student_p3_suspended
            phase_name = "Phase 3 (PAC+SGD+ET+SVM+LR)"

        if len(log) < self.STUDENT_WIN_RATE_MIN_TRADES:
            # Decay thinned the log below minimum — unsuspend if currently suspended
            if suspended:
                if phase == 2:
                    self._student_p2_suspended = False
                else:
                    self._student_p3_suspended = False
                msg = (
                    f"✅ [ASA Student] {self.symbol} {phase_name}: win rate window thinned "
                    f"({len(log)} recent entries < min={self.STUDENT_WIN_RATE_MIN_TRADES}). "
                    f"Student unsuspended — insufficient recent evidence to maintain suspension."
                )
                print(msg)
                send_notification(msg)
            return

        window   = log[-self.STUDENT_WIN_RATE_WINDOW:]
        wins     = sum(1 for t in window if t["win"])
        win_rate = wins / len(window)

        if not suspended and win_rate < self.STUDENT_WIN_RATE_MIN:
            if phase == 2:
                self._student_p2_suspended = True
            else:
                self._student_p3_suspended = True
            msg = (
                f"⚠️ [ASA Student] {self.symbol} {phase_name}: win rate FAILED — "
                f"win_rate={win_rate:.0%} over last {len(window)} trades "
                f"(floor={self.STUDENT_WIN_RATE_MIN:.0%}). "
                f"Student suspended — falling back to Phase 1 (ET+GNB)."
            )
            print(msg)
            send_notification(msg)

        elif suspended and win_rate >= self.STUDENT_WIN_RATE_RESUME:
            if phase == 2:
                self._student_p2_suspended = False
            else:
                self._student_p3_suspended = False
            msg = (
                f"✅ [ASA Student] {self.symbol} {phase_name}: win rate RECOVERED — "
                f"win_rate={win_rate:.0%} over last {len(window)} trades "
                f"(resume={self.STUDENT_WIN_RATE_RESUME:.0%}). "
                f"Student unsuspended."
            )
            print(msg)
            send_notification(msg)

        else:
            status = "SUSPENDED" if suspended else "OK"
            print(
                f"[ASA Student WR] {self.symbol} {phase_name}: "
                f"win_rate={win_rate:.0%} ({wins}/{len(window)}) "
                f"decay_window={len(log)} — status={status}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # HMM REGIME OUTCOME TRACKING
    # Learns which HMM regimes are profitable from real closed trades.
    # Gate stays open until REGIME_MIN_TRADES per regime are accumulated.
    # After that, regimes with win rate below REGIME_WIN_FLOOR are blocked.
    # ─────────────────────────────────────────────────────────────────────────

    def _get_dominant_regime(self) -> str:
        """
        Return the dominant HMM regime label for the current bar.
        Reads from _hmm_posteriors [choppy, volatile, trending].
        Returns 'unknown' if posteriors are uniform or HMM not ready.
        """
        posteriors = getattr(self, "_hmm_posteriors", None)
        if posteriors is None or len(posteriors) < 3:
            return "unknown"
        labels = ["choppy", "volatile", "trending"]
        idx    = int(np.argmax(posteriors))
        # Only label as dominant if it clearly leads — otherwise call it unknown
        if posteriors[idx] < 0.55:
            return "unknown"
        return labels[idx]

    def record_regime_outcome(self, regime: str, profit_pct: float) -> None:
        """
        Record the win/loss outcome of a closed trade against the HMM regime
        that was dominant at entry.

        Parameters
        ----------
        regime     : dominant regime label at trade entry ("choppy", "volatile",
                     "trending", or "unknown").
        profit_pct : signed P&L fraction (+ve = win, -ve or 0 = loss).
        """
        if regime == "unknown":
            return   # unknown regime gives no signal — don't pollute the log
        win = profit_pct > 0
        self._regime_outcome_log.append({
            "regime": regime,
            "win":    win,
            "ts":     tm.time(),
        })
        win_rates = self._get_regime_win_rates()
        wr = win_rates.get(regime)
        if wr is not None:
            status = f"win_rate={wr:.0%}"
            blocked = wr < self.REGIME_WIN_FLOOR
            print(
                f"[REGIME] {self.symbol}: {regime} outcome={'WIN' if win else 'LOSS'} "
                f"— {status} "
                f"({'🚫 BLOCKED' if blocked else '✅ active'})"
            )

    def _get_regime_win_rates(self) -> dict:
        """
        Compute win rate per regime from _regime_outcome_log.

        Only entries within REGIME_DECAY_HOURS (48h) are counted — older
        trades age out automatically so a regime shift shows up in the win
        rate within 48 hours rather than being diluted by hundreds of old
        trades from the previous regime.

        Returns a dict mapping regime label → win rate (float 0-1)
        ONLY for regimes that have at least REGIME_MIN_TRADES recent entries.
        Regimes below the minimum sample threshold are omitted — the gate
        stays open for those regimes until enough data accumulates.
        """
        from collections import defaultdict
        decay_hours  = getattr(self, "REGIME_DECAY_HOURS", 48.0)
        cutoff       = tm.time() - decay_hours * 3600.0
        counts       = defaultdict(lambda: {"wins": 0, "total": 0})

        for entry in self._regime_outcome_log:
            # Only count entries within the decay window
            if entry.get("ts", 0) < cutoff:
                continue
            r = entry.get("regime")
            if r and r != "unknown":
                counts[r]["total"] += 1
                if entry.get("win"):
                    counts[r]["wins"] += 1

        result = {}
        for regime, data in counts.items():
            if data["total"] >= self.REGIME_MIN_TRADES:
                result[regime] = data["wins"] / data["total"]
        return result

    def _regime_gate_allows(self) -> tuple:
        """
        Check whether the current dominant regime allows a signal.

        Returns
        -------
        (allowed: bool, reason: str)
            allowed = True  → fire signal normally
            allowed = False → block signal, reason explains why
        """
        regime = self._get_dominant_regime()
        if regime == "unknown":
            return True, ""   # not enough HMM certainty — don't block

        win_rates = self._get_regime_win_rates()
        if regime not in win_rates:
            # Fewer than REGIME_MIN_TRADES recent entries — still learning, gate open
            decay_hours = getattr(self, "REGIME_DECAY_HOURS", 48.0)
            cutoff      = tm.time() - decay_hours * 3600.0
            count = sum(
                1 for e in self._regime_outcome_log
                if e.get("regime") == regime and e.get("ts", 0) >= cutoff
            )
            return True, f"learning ({count}/{self.REGIME_MIN_TRADES} recent trades)"

        wr = win_rates[regime]
        if wr < self.REGIME_WIN_FLOOR:
            return False, (
                f"regime={regime} win_rate={wr:.0%} "
                f"< floor={self.REGIME_WIN_FLOOR:.0%}"
            )
        return True, f"regime={regime} win_rate={wr:.0%}"

    def _resolve_guardian_shadow_probes(self, df_1m: pd.DataFrame) -> None:
        """
        Called every bar close from update_live() — regardless of whether the
        Guardian is currently suspended.

        For each pending shadow probe whose forward window (_tuned_bars bars)
        has now elapsed, measure the actual price outcome and feed a virtual
        win/loss back into _guardian_trade_log, then call _check_guardian_win_rate
        so unsuspension can happen as soon as enough quality evidence accumulates.

        Outcome rules (mirror _label_bar):
          Virtual WIN  : price moved >= _tuned_mfe ATR in the predicted direction
                         within the window WITHOUT first crossing _tuned_mae ATR
                         against it.
          Virtual LOSS : price crossed _tuned_mae ATR against the direction before
                         reaching the MFE target, OR window expired with no MFE hit.

        Only probes whose window is fully complete are resolved — partial windows
        are left in the queue for future bar closes to resolve.
        """
        if not self._guardian_shadow_probes:
            return

        _tb       = getattr(self, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS)
        _mfe      = getattr(self, "_tuned_mfe",  AutonomousStrategyAgent.LABEL_MIN_MFE)
        _mae      = getattr(self, "_tuned_mae",  AutonomousStrategyAgent.LABEL_MAX_MAE)
        n_bars    = len(df_1m)
        resolved  = []

        # Shadow probes store a unix timestamp ("ts") at signal time.
        # We locate bars that occurred AFTER that timestamp in the current df_1m
        # rather than relying on the raw "bar_idx" (an absolute integer from a
        # prior df_1m window that becomes meaningless after restarts or window slides).
        try:
            df_index_ts = df_1m.index
            # Normalise index to unix seconds for comparison
            if hasattr(df_index_ts, 'asi8'):
                # DatetimeIndex — convert to seconds
                # Ensure UTC naive comparison to avoid timezone offset bugs
                if hasattr(df_index_ts, 'tz') and df_index_ts.tz is not None:
                    # Convert to UTC first, then to unix timestamp
                    df_ts_arr = df_index_ts.tz_convert('UTC').asi8 / 1e9
                else:
                    df_ts_arr = df_index_ts.asi8 / 1e9
            else:
                df_ts_arr = None
        except Exception:
            df_ts_arr = None

        for probe in list(self._guardian_shadow_probes):
            signal_bar = probe["bar_idx"]          # kept for logging only
            probe_ts   = probe.get("ts", 0)

            # Determine how many confirmed bars have closed since the signal.
            # Primary: use timestamp comparison against df_1m index.
            # Fallback: use raw bar_idx arithmetic (same-session, no restart).
            if df_ts_arr is not None and probe_ts > 0:
                bars_after = int(np.sum(df_ts_arr > probe_ts))
                bars_since = bars_after
            else:
                bars_since = (n_bars - 1) - signal_bar

            if bars_since < _tb:
                continue   # forward window not yet complete

            # Slice the forward window using timestamp — avoids stale index arithmetic
            if df_ts_arr is not None and probe_ts > 0:
                # All bars strictly after the signal timestamp, capped to _tb bars
                after_mask = df_ts_arr > probe_ts
                after_idx  = np.where(after_mask)[0]
                if len(after_idx) == 0:
                    resolved.append(probe)
                    continue
                start = int(after_idx[0])
                end   = min(start + _tb, n_bars)
            else:
                # Fallback: raw index arithmetic (valid within same session)
                start = signal_bar + 1
                end   = min(signal_bar + _tb + 1, n_bars)

            if end <= start:
                resolved.append(probe)
                continue

            future       = df_1m.iloc[start:end]
            atr          = probe["atr"]
            entry_close  = probe["entry_close"]
            direction    = probe["dir"]

            if atr <= 0 or future.empty:
                resolved.append(probe)
                continue

            mfe_target = _mfe * atr
            mae_limit  = _mae * atr
            virtual_win = False

            # Vectorised scan — avoids iterrows() over up to _tb rows × 100 probes.
            highs = future["high"].values.astype(float)
            lows  = future["low"].values.astype(float)

            if direction == "bullish":
                for j in range(len(highs)):
                    if (entry_close - lows[j]) >= mae_limit:
                        break   # MAE breached first — loss
                    if (highs[j] - entry_close) >= mfe_target:
                        virtual_win = True
                        break
            else:  # bearish
                for j in range(len(highs)):
                    if (highs[j] - entry_close) >= mae_limit:
                        break   # MAE breached first — loss
                    if (entry_close - lows[j]) >= mfe_target:
                        virtual_win = True
                        break

            self._guardian_trade_log.append({
                "dir":    direction,
                "win":    bool(virtual_win),  # numpy.bool_ from vectorised scan is not JSON serializable
                "ts":     probe["ts"],
                "source": "shadow",
            })
            resolved.append(probe)
            print(
                f"[ASA Guardian Shadow] {self.symbol}: probe resolved — "
                f"dir={direction} win={virtual_win} "
                f"(bar_idx={signal_bar} bars_elapsed={bars_since})"
            )

        # Remove resolved probes from the queue
        for probe in resolved:
            try:
                self._guardian_shadow_probes.remove(probe)
            except ValueError:
                pass

        # Re-evaluate win rate after resolution — may trigger unsuspend
        if resolved:
            self._check_guardian_win_rate()

    def guardian_win_rate_summary(self) -> dict:
        """Diagnostic: Guardian win rate stats including shadow probes and decay."""
        now    = tm.time()
        cutoff = now - self.GUARDIAN_DECAY_WINDOW_HOURS * 3600.0
        all_log = list(self._guardian_trade_log)
        log     = [t for t in all_log if t.get("ts", 0) >= cutoff]
        if not log:
            return {
                "message":              "No recent Guardian trades within decay window.",
                "total_log_entries":    len(all_log),
                "decay_window_hours":   self.GUARDIAN_DECAY_WINDOW_HOURS,
                "pending_shadow_probes": len(self._guardian_shadow_probes),
                "suspended":            self._guardian_win_rate_suspended,
            }
        window   = log[-self.GUARDIAN_WIN_RATE_WINDOW:]
        wins     = sum(1 for t in window if t["win"])
        win_rate = wins / len(window)
        real_trades   = sum(1 for t in window if t.get("source") != "shadow")
        shadow_trades = sum(1 for t in window if t.get("source") == "shadow")
        return {
            "total_log_entries":     len(all_log),
            "recent_entries_in_decay_window": len(log),
            "window_size":           len(window),
            "wins_in_window":        wins,
            "win_rate":              round(win_rate, 4),
            "real_trades_in_window": real_trades,
            "shadow_trades_in_window": shadow_trades,
            "pending_shadow_probes": len(self._guardian_shadow_probes),
            "suspended":             self._guardian_win_rate_suspended,
            "floor":                 self.GUARDIAN_WIN_RATE_MIN,
            "resume_threshold":      self.GUARDIAN_WIN_RATE_RESUME,
            "decay_window_hours":    self.GUARDIAN_DECAY_WINDOW_HOURS,
        }

    def shadow_summary(self) -> dict:
        """Diagnostic: how many signals have fired and what they looked like."""
        if not self.shadow_log:
            return {"message": "No ASA signals logged yet."}
        total = len(self.shadow_log)
        bull  = sum(1 for s in self.shadow_log if s["dir"] == "bullish")
        bear  = sum(1 for s in self.shadow_log if s["dir"] == "bearish")
        return {
            "total_signals":  total,
            "bullish":        bull,
            "bearish":        bear,
            "avg_confidence": round(float(np.mean([s["conf"] for s in self.shadow_log])), 4),
            "last_5":         self.shadow_log[-5:],
        }


class SniperMomentumChecker:
    def __init__(self, db,start_hour=6, end_hour=22,
                 scaler_min_samples=50,
                 pos_required=30,
                 neg_required=30,
                 batch_retrain_size=60,
                 batch_window=30,
                 ml_base_threshold=0.65):

        # ----- Signal constants -----
        self.SIGNAL_MSS_RETRACE = 1
        self.SIGNAL_1M_SWEEP = 2
        self.SIGNAL_5M_SWEEP = 3
        
        self.db = db

        # Data & concurrency
        self.data_1m = None
        self.data_5m = None
        self._lock = asyncio.Lock()
        self.signal_history = deque(maxlen=1000)
        self._open_trades = {}
        self._last_mss_idx = {}
        # True while track_sniper is running for this symbol.
        # All notify_admin calls in check_trade_signal and the main loop
        # check this flag and are silenced while tracking is active.
        # Only SL-per-bar updates inside track_sniper are allowed through.
        self._tracking_active = False
        self.class_counts = {0: 0, 1: 0}
        self.pos_seen = 0
        self.neg_seen = 0
        # Learning guard parameters (runtime only)
        self.learning_frozen = False
        self.degradation_window = 30
        self.min_degradation_samples = 20
        self.min_acceptable_win_rate = 0.4
        self.model_ready = False
       
        self._learner_ready_notified = False
  
        
        self._last_model_sync_ts= 0.0

        # ----- Rolling MAE windows -----
        self.recent_mae_by_signal = {
            self.SIGNAL_1M_SWEEP: deque(maxlen=20),
            self.SIGNAL_5M_SWEEP: deque(maxlen=20),
            self.SIGNAL_MSS_RETRACE: deque(maxlen=20),
        }
        self.best_reward_mae_by_signal = {}
        #self.recent_mae_by_signal = {}
        self._is_retraining = False
             

        self.reward_improve_eps = 1e-4

        # Scaler / ML config
        #self.scaler = OnlineScaler()
        #self.scaler.min_samples = getattr(self.scaler, "min_samples", scaler_min_samples)

        # ML warm-up and retrain configs
        self.pos_required = pos_required
        self.neg_required = neg_required
        self.min_total_required = self.pos_required + self.neg_required
        self.batch_retrain_size = batch_retrain_size
        self.batch_window = batch_window
        self.ml_base_threshold = ml_base_threshold
        self._pending_impulse_pullback = None
        self.context = None
        self._state_save_scheduled = False  # debounce flag for _save_strategy_state
   
        

        # bookkeeping
        self._last_train_size = 0
        self._model_initialized = False
        self.model_accuracy = 0.55
        self.cluster_cache = {}
        self.state = None
        self.direction = None


        # MSS / sweep state
        self._last_swing_lo_idx = None
        self._last_swing_hi_idx = None
        self._seen_swing_lo_idx = None
        self._seen_swing_hi_idx = None

        self._pending_5m_sweep = None
        self._pending_5m_pivot_idx = None
        self._pending_5m_pivot_price = None
        self._pending_5m_sweep_time = None
        self._pending_sweep = None

        self._pending_mss = None
        self._pending_pivot_idx = None
        self._pending_pivot_price = None
        self._pending_sweep_time = None
        self._pending_is_pin_bar = None

        # Persistent 5m MSS state — anchored when a shift fires on a confirmed
        # closed bar, then leg_end tracks dynamically as price extends.
        # Cleared when price closes back through the origin (structure invalidated).
        # Separate state per side — anchored when shift fires, cleared on invalidation
        self._last_5m_mss_bull = None  # dict: {side, origin, protected_time, shift_idx, leg_col}
        self._last_5m_mss_bear = None

        # trading hours
        self.trade_start = dt_time(start_hour, 0)
        self.trade_end = dt_time(end_hour, 0)

         



        # feature names (unchanged)
        self.feature_names = [
            "adx_1m", "atr_dev_1m", "rsi_dev_1m", "sin_time",
            "is_bullish_engulfing", "is_bearish_engulfing","is_pin_bar", "cos_time", "direction","structural_bias","entropy","atr_percentile"
        ]
        self.learner = OnlineTradeLearner(self.feature_names)

        # ---- EXIT LEARNER ----
        self.exit_learner = ExitOnlineLearner()
        self.exit_model_ready = False
        self._exit_learner_ready_notified = False
        self._last_exit_model_sync_ts = 0.0

        # ---- AUTONOMOUS STRATEGY AGENT ----
        # Constructed here with a placeholder symbol; set_symbol() must be called
        # in monitor_Sniper before initial_train() so that MongoDB keys and
        # Telegram notifications use the correct symbol name from the very first call.
        self.asa = AutonomousStrategyAgent(symbol="__unset__", checker=self)
        self._asa_trained = False   # flips True after initial_train completes

    def set_symbol(self, symbol: str) -> None:
        """Patch the symbol onto self and self.asa after construction.
        Must be called before initial_train() or any asa method that touches the DB.
        """
        self.symbol = symbol
        self.asa.symbol = symbol

        # ---- BLOCKED TRADE SHADOW TRACKER ----
        # When the entry learner blocks a signal (pre-gate-ready), we store the
        # setup here and re-evaluate after 20 bars (minutes). If price moved in
        # the predicted direction by > min_profit without hitting the SL, the
        # block was wrong — label=1 fed back to the learner. Otherwise label=0.
        # Capped at 50 pending observations to prevent unbounded memory growth.
        self._blocked_trades: deque = deque(maxlen=50)

    # -------------------------
    # Helper & guards

    @property
    def _learner_gate_ready(self) -> bool:
        """
        Returns True only when the entry learner has enough closed trades to
        make its blocking decisions meaningful.

        Two conditions must both be True:
          1. model_ready=True  — normalizer has seen 10+ live obs (predict_proba works)
          2. recent_results >= 20 — get_dynamic_threshold has left its default 0.55
             and is now using real rolling win rate

        Below 20 closed trades the threshold is the cold-start default (0.55) and
        the SGD weights are near-zero — predict_proba returns ~0.5 for everything.
        Blocking on that is pure noise. Signals should pass through until the learner
        has earned its blocking rights with real trade history.
        """
        return (
            self.model_ready
            and len(self.learner.recent_results) >= 20
        )

    @property
    def _exit_learner_gate_ready(self) -> bool:
        """
        Returns True only when the exit learner has seen enough bar snapshots
        across enough trades to make meaningful exit and ATR trail decisions.

        Two conditions must both be True:
          1. exit_model_ready=True  — normalizer has seen 10+ live obs
          2. completed_trades >= MIN_EXIT_TRADES (10) — the learner has seen
             outcomes from at least 10 CLOSED trades. Bar snapshots are NOT
             a substitute: a single 20-bar trade would satisfy recent_results>=20
             in one go, but the model has only seen one outcome and its weights
             are still near-zero noise.

        Below MIN_EXIT_TRADES closed trades, should_exit_now returns noise and
        get_atr_multiplier returns ~1.85 for every bar regardless of trade state.
        Fall back to fixed atr_factor and never trigger early exits until the
        model has earned it with real closed-trade history.

        NOTE: get_atr_multiplier is only used for NON-ASA trails. ASA trades
        use initial_sl_dist exclusively and are unaffected by this gate.
        """
        return (
            self.exit_model_ready
            and self.exit_learner.completed_trades >= ExitOnlineLearner.MIN_EXIT_TRADES
        )

    def is_normal_vol(self, df, atr_window=50, std_dev_mult=2.0):
        # 1. Defensive guards
        if df is None or len(df) < atr_window + 5: # Extra padding for rolling calcs
            return False
        
        required_cols = ["high", "low", "open", "close", "ATR", "ADX"]
        if not all(col in df.columns for col in required_cols):
            return False
    
        # 2. Get current values
        current_candle = df.iloc[-1]
        atr = current_candle['ATR']
        adx = current_candle['ADX']
        
        # 3. Calculate "Volatility of Volatility" 
        # This checks if the ATR itself is spiking wildly
        atr_ma = df['ATR'].rolling(window=atr_window).mean()
        atr_std = df['ATR'].rolling(window=atr_window).std()
        
        upper_vol_limit = atr_ma.iloc[-1] + (std_dev_mult * atr_std.iloc[-1])
        
        # 4. Body-to-Range Ratio (The Spike Crusher)
        # Measures how much of the candle is 'meat' vs 'wick'
        candle_range = current_candle['high'] - current_candle['low']
        candle_body = abs(current_candle['close'] - current_candle['open'])
        
        # Avoid division by zero on flat candles
        body_ratio = candle_body / candle_range if candle_range != 0 else 0
    
        # 5. Logical Checks
        is_trending = adx > 25  # Increased slightly to ensure momentum
        vol_is_stable = atr < upper_vol_limit  # Current ATR isn't an outlier
        not_spiky = body_ratio > 0.4  # At least 40% of the candle is the body
        
        # Optional: Check if the last 3 candles had massive wicks
        # (High - Low) / (Average ATR) > 2.0 would indicate a spike
        is_not_erratic = candle_range < (2.5 * atr_ma.iloc[-1])
    
        return is_trending and vol_is_stable and not_spiky and is_not_erratic
    
            
        

    def _in_trading_hours(self, ts):
        t = ts.time()
        return self.trade_start <= t <= self.trade_end

    @staticmethod
    def clean_tz(df):
        df = df.copy()
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df

    def _df_has_columns_and_length(self, df, cols, min_len=1):
        if df is None or not hasattr(df, "columns"):
            return False
        for c in cols:
            if c not in df.columns:
                return False
        if len(df) < min_len:
            return False
        return True

    async def _snapshot_pending_mss(self):
        """Return a shallow copy of pending MSS while holding the lock briefly."""
        async with self._lock:
            p = self._pending_mss.copy() if isinstance(self._pending_mss, dict) else self._pending_mss
        return p
        



    def check_valid_liquidity_context(
        self,
        df_5m: pd.DataFrame,
        signal_price: float,
        df_1m: Optional[pd.DataFrame] = None,
        desired_dir: Optional[str] = None,
        atr_window: int = 14,
        swing_lookback: int = 20,
        fvg_lookback_bars: int = 50,
        lookback_window: int = 100,
    ) -> Dict[str, Any]:
        """
        Analyzes market structure to determine structural bias and regime state.

        Entry model (trend-following with value entry):
        ------------------------------------------------
        BULLISH signal requires ALL of:
            1. Bullish BOS confirmed — price has closed above a prior Swing_High
            2. The displacement leg (swing_low → swing_high) clears k_threshold ATRs
            3. signal_price is in DISCOUNT — between the swing_low origin and
               the 50% midpoint of the leg (lower half = value area)
            4. structural_bias > dyn_bias_limit
            5. entropy < dyn_entropy_cap
            6. structural_trend != 'bearish'  (double guard)

        BEARISH signal requires ALL of:
            1. Bearish BOS confirmed — price has closed below a prior Swing_Low
            2. The displacement leg (swing_high → swing_low) clears k_threshold ATRs
            3. signal_price is in PREMIUM — between the 50% midpoint and the
               swing_high origin (upper half = overvalued area)
            4. structural_bias < -dyn_bias_limit
            5. entropy < dyn_entropy_cap
            6. structural_trend != 'bullish'  (double guard)
        """

        # Initialize constants
        regime_thresh    = RegimeThresholds()
        modifiers_const  = ModifierConstants()
        threshold_scale  = ThresholdScaling()
        fvg_const        = FVGConstants()

        # -------------------------------------------------------
        # 0. Data Validation
        # -------------------------------------------------------
        validation_result = _validate_input_data(df_5m, lookback_window)
        if validation_result is not None:
            return validation_result

        df_5m = _ensure_datetime_index(df_5m)
        _validate_required_columns(df_5m)

        # -------------------------------------------------------
        # 1. Pure Relative Volatility Base
        # -------------------------------------------------------
        atr_series   = _calculate_or_extract_atr(df_5m, atr_window)
        current_atr  = max(float(atr_series.iloc[-1]), 1e-9)
        atr_percentile = _calculate_percentile(atr_series, lookback_window, current_atr)

        # -------------------------------------------------------
        # 2. Regime Classification
        # -------------------------------------------------------
        regime_metrics = _calculate_regime_metrics(
            df_5m, atr_series, current_atr, lookback_window
        )

        current_direction = regime_metrics["current_direction"]

        regime_state = _classify_regime(
            atr_percentile=atr_percentile,
            comp_percentile=regime_metrics['comp_percentile'],
            atr_slope=regime_metrics['atr_slope'],
            trend_percentile=regime_metrics['trend_percentile'],
            efficiency=regime_metrics['efficiency'],
            spread_velocity=regime_metrics['spread_velocity'],
            thresholds=regime_thresh
        )

        # -------------------------------------------------------
        # 3. Regime-Dependent Modifiers
        # -------------------------------------------------------
        modifiers = _get_regime_modifiers(regime_state)

        # -------------------------------------------------------
        # 4. Volatility-Linked Thresholds
        # -------------------------------------------------------
        dynamic_thresholds = _calculate_dynamic_thresholds(
            atr_percentile, modifiers, threshold_scale
        )

        # -------------------------------------------------------
        # 5. MSS Structure Detection
        #    Use identify_market_structure_shift2 to get the most recent
        #    MSS on the 5m chart. The Protected_Swing_Time gives the origin
        #    (fib_start) and Broken_Level gives the top/bottom of the leg
        #    (fib_end) — exactly how strategy1m_simplified defines its leg.
        # -------------------------------------------------------
        empty_structure = {
            'bos_level': None, 'origin': None, 'displacement': 0.0,
            'midpoint': None, 'timestamp': None, 'valid': False
        }

        df_mss = identify_market_structure_shift2(df_5m)

        # Normalise df_5m to tz-naive once for all _build_structure_from_mss calls.
        # identify_market_structure_shift2 strips tz from its internal copy, so
        # Protected_Swing_Time and shift index values come back tz-naive. Without
        # this, every index lookup silently fails and returns empty_structure.
        df_5m_ctx_naive = df_5m
        if hasattr(df_5m.index, 'tz') and df_5m.index.tz is not None:
            df_5m_ctx_naive = df_5m.copy()
            df_5m_ctx_naive.index = df_5m_ctx_naive.index.tz_localize(None)


        def _build_structure_from_mss(side):
            # ── REAL-TIME PERSISTENT DYNAMIC ZONE ───────────────────────────
            # Fib is drawn from:
            #   0% = swing low that formed between the broken swing high and
            #        the break candle (the retrace low before the rally) — FIXED
            # 100% = furthest high/low price has reached since the shift — DYNAMIC
            #        Starts at Impulse_End_Price, extends as price moves further.
            #        Only moves in the direction of the shift, never retracts.
            #
            # The 50% midpoint updates as fib_end extends — so the discount/premium
            # zone rises/falls with price, keeping the zone relevant as the leg grows.
            #
            # A new shift on a new swing high/low replaces the stored state entirely,
            # re-anchoring the fib to the new leg.
            #
            # Step 1: New shift on last confirmed closed candle (iloc[-2]) → anchor zone.
            # Step 2: No new shift → extend fib_end if price has moved further.
            # Step 3: Price closes back through origin → invalidate and clear.
            #
            # iloc[-1] = forming candle (incomplete — ignore)
            # iloc[-2] = last confirmed closed 5m candle
            shift_col  = 'Bullish_Shift' if side == 'bull' else 'Bearish_Shift'
            price_col  = 'low'  if side == 'bull' else 'high'
            state_key  = f'_last_5m_mss_{side}'

            confirmed_bar = df_mss.iloc[-2]
            confirmed_idx = df_mss.index[-2]

            # ── NEW SHIFT: anchor fresh zone ──
            if confirmed_bar[shift_col]:
                protected_time    = confirmed_bar['Protected_Swing_Time']
                broken_level      = confirmed_bar['Broken_Level']
                impulse_end_price = confirmed_bar['Impulse_End_Price']
                if pd.isna(protected_time) or pd.isna(broken_level) or pd.isna(impulse_end_price):
                    setattr(self, state_key, None)
                    return empty_structure.copy()
                protected_time = pd.Timestamp(protected_time)
                if protected_time.tzinfo is not None:
                    protected_time = protected_time.tz_convert(None)
                if protected_time not in df_5m_ctx_naive.index:
                    setattr(self, state_key, None)
                    return empty_structure.copy()

                # origin = the between retrace low/high (fib 0%) — fixed forever
                origin_price = float(df_5m_ctx_naive.at[protected_time, price_col])
                # fib_end starts at the break candle high/low — extends dynamically
                fib_end      = float(impulse_end_price)

                setattr(self, state_key, {
                    'side':        side,
                    'origin':      origin_price,
                    'fib_end':     fib_end,
                    'shift_idx':   confirmed_idx,
                })
                print(f"[5M MSS] {side.upper()} shift anchored at {confirmed_idx} | "
                      f"origin={origin_price:.5f} fib_end={fib_end:.5f}")

            # ── RETRIEVE STORED STATE ──
            stored = getattr(self, state_key, None)
            if stored is None:
                return empty_structure.copy()

            origin_price = stored['origin']
            shift_idx    = stored['shift_idx']

            # ── INVALIDATION: price closed back through the origin ──
            current_close = float(df_5m_ctx_naive['close'].iloc[-1])
            if side == 'bull' and current_close < origin_price:
                setattr(self, state_key, None)
                return empty_structure.copy()
            if side == 'bear' and current_close > origin_price:
                setattr(self, state_key, None)
                return empty_structure.copy()

            # ── DYNAMIC FIB END: extends as price moves further in direction ──
            # Sliced from shift_idx so we only track price movement after the break.
            # fib_end only moves in the direction of the shift — never retracts.
            # This keeps the zone relevant as the impulse leg grows.
            df_leg = df_5m_ctx_naive.loc[shift_idx:]
            if df_leg.empty:
                return empty_structure.copy()

            prev_fib_end = stored['fib_end']
            if side == 'bull':
                # fib_end moves up as price makes new highs, never comes back down
                fib_end = max(stored['fib_end'], float(df_leg['high'].max()))
            else:
                # fib_end moves down as price makes new lows, never comes back up
                fib_end = min(stored['fib_end'], float(df_leg['low'].min()))

            # Update stored fib_end so next call inherits the latest extension
            stored['fib_end'] = fib_end

            # Midpoint updates with fib_end — zone ceiling/floor rises/falls with price
            midpoint = (fib_end + origin_price) / 2.0

            # Notify when the leg has extended — zone boundaries have changed
            fib_extended = abs(fib_end - prev_fib_end) > 1e-9
            if fib_extended:
                new_zone  = _calculate_discount_premium_zone(
                    {'bos_level': fib_end, 'origin': origin_price,
                     'midpoint': midpoint, 'valid': True}, side
                )
                zone_low  = new_zone.get('zone_low')
                zone_high = new_zone.get('zone_high')
                zl = f"{zone_low:.5f}"  if zone_low  is not None else "N/A"
                zh = f"{zone_high:.5f}" if zone_high is not None else "N/A"
                icon = "🟢" if side == "bull" else "🔴"
                label = "Discount (Bull)" if side == "bull" else "Premium (Bear)"
                print(f"[ZONE] {self.symbol}: {icon} {label} extended — origin={origin_price:.5f} leg={prev_fib_end:.5f}→{fib_end:.5f} zone={zl}→{zh}")

            leg_size     = abs(fib_end - origin_price)
            displacement = leg_size / current_atr
            if displacement < dynamic_thresholds['k_threshold']:
                return empty_structure.copy()

            return {
                'bos_level':    fib_end,       # dynamic fib top/bottom (fib 100%)
                'origin':       origin_price,   # fixed retrace low/high (fib 0%)
                'midpoint':     midpoint,        # 50% — updates as fib_end extends
                'displacement': float(displacement),
                'timestamp':    shift_idx,
                'valid':        True
            }
            

        bull_structure = _build_structure_from_mss('bull')
        bear_structure = _build_structure_from_mss('bear')

        bull_disp_norm = _normalize_displacement(
            bull_structure['displacement'],
            dynamic_thresholds['k_threshold'],
            2.0  # MAX_DISPLACEMENT_CAP
        )
        bear_disp_norm = _normalize_displacement(
            bear_structure['displacement'],
            dynamic_thresholds['k_threshold'],
            2.0
        )

        # -------------------------------------------------------
        # 5.5 Discount / Premium Zone Calculation
        # -------------------------------------------------------
        bull_zone = _calculate_discount_premium_zone(bull_structure, 'bull')
        bear_zone = _calculate_discount_premium_zone(bear_structure, 'bear')

        # -------------------------------------------------------
        # 5.6 Structural Trend Direction — dual timeframe alignment
        # Both 5m and 1m must agree for a confirmed trend direction.
        # If they disagree the combined trend is 'neutral' so no hard
        # gate is applied and no signal is blocked by a conflicting TF.
        # -------------------------------------------------------
        trend_5m = _get_structural_trend(df_5m, swing_lookback=20, min_swings=2)
        trend_1m = _get_structural_trend(df_1m, swing_lookback=10, min_swings=2) \
            if df_1m is not None and len(df_1m) >= 10 else "neutral"

        # Strict alignment: BOTH timeframes must explicitly agree.
        # If either is neutral or they point in opposite directions,
        # structural_trend is forced to 'neutral' — no hard gate fires
        # and no trade is taken until both timeframes confirm the same direction.
        if trend_5m == trend_1m and trend_5m != "neutral":
            structural_trend = trend_5m          # both agree — confirmed
        else:
            structural_trend = "neutral"         # any disagreement or neutrality blocks the gate

        # -------------------------------------------------------
        # 6. FVG Gradient
        # -------------------------------------------------------
        fvg_grad_bull = _get_fvg_gradient(df_5m, signal_price, "bull", fvg_lookback_bars)
        fvg_grad_bear = _get_fvg_gradient(df_5m, signal_price, "bear", fvg_lookback_bars)

        # -------------------------------------------------------
        # 7. Final Weighting & STRICT Trend Gating
        # -------------------------------------------------------
        dyn_fvg_weight = (
            fvg_const.BASE_FVG_WEIGHT +
            (atr_percentile * fvg_const.FVG_WEIGHT_MULTIPLIER)
        ) * modifiers["fvg_weight"]

        bull_base = (bull_disp_norm * modifiers["structure_weight"]) if bull_disp_norm > 0 else 0.0
        bear_base = (bear_disp_norm * modifiers["structure_weight"]) if bear_disp_norm > 0 else 0.0

        bull_weight = (bull_base + fvg_grad_bull * dyn_fvg_weight) * dynamic_thresholds['chop_factor']
        bear_weight = (bear_base + fvg_grad_bear * dyn_fvg_weight) * dynamic_thresholds['chop_factor']

        # --- STRICT HARD GATE ---
        if structural_trend == "bullish":
            bear_weight = 0.0
        elif structural_trend == "bearish":
            bull_weight = 0.0

        # Counter-trend penalty in mature trends
        if regime_state == "TREND_MATURITY":
            bull_weight, bear_weight = _apply_trend_maturity_penalty(
                bull_weight, bear_weight,
                regime_metrics['ema_raw_spread'],
                modifiers_const.TREND_COUNTER_PENALTY
            )

        # Directional sigmoid penalty
        dir_thresh = modifiers.get("dir_thresh", 0.35)
        bull_weight = _apply_direction_penalty(bull_weight, current_direction, dir_thresh, "bull")
        bear_weight = _apply_direction_penalty(bear_weight, current_direction, dir_thresh, "bear")

        # -------------------------------------------------------
        # 8. Entropy Calculation
        # -------------------------------------------------------
        total_strength = bull_weight + bear_weight + 1e-9
        entropy_metrics = _calculate_enhanced_entropy(
            bull_weight=bull_weight, bear_weight=bear_weight,
            bull_disp_norm=bull_disp_norm, bear_disp_norm=bear_disp_norm,
            fvg_grad_bull=fvg_grad_bull, fvg_grad_bear=fvg_grad_bear,
            regime_state=regime_state,
            structural_trend=structural_trend
        )

        entropy = entropy_metrics['composite_entropy']
        structural_bias = np.clip(
            (bull_weight - bear_weight) / total_strength, -1.0, 1.0
        )

        # -------------------------------------------------------
        # 9. Final Signal Flags
        #
        # Bullish: BOS up confirmed + bias/entropy pass + trend not bearish
        # Bearish: BOS down confirmed + bias/entropy pass + trend not bullish
        #
        # NOTE: is_in_discount / is_in_premium removed from here intentionally.
        # They are checked at the actual entry trigger (sweep candle / MSS pattern)
        # using bull_structure / bear_structure from the return dict.
        # Checking zone here conflicts with structural_bias — price pulling back
        # into discount weakens bias simultaneously, creating an almost impossible
        # window where both are true at the same time.
        # -------------------------------------------------------
        return {
            "structural_bias": round(float(structural_bias), 4),
            "entropy": round(float(entropy), 4),
            "bullish": (
                bull_structure['valid']
                and structural_bias > dynamic_thresholds['dyn_bias_limit']
                and entropy < dynamic_thresholds['dyn_entropy_cap']
                and structural_trend == "bullish"
            ),
            "bearish": (
                bear_structure['valid']
                and structural_bias < -dynamic_thresholds['dyn_bias_limit']
                and entropy < dynamic_thresholds['dyn_entropy_cap']
                and structural_trend == "bearish"
            ),
            # Structural legs exposed so entry strategies can check
            # discount / premium at the moment of entry using the correct leg.
            "bull_structure": bull_structure,
            "bear_structure": bear_structure,
            "bull_zone":      bull_zone,
            "bear_zone":      bear_zone,
            "regime_info": {
                "state": regime_state,
                "atr_p": round(atr_percentile, 2),
                "trend_p": round(regime_metrics['trend_percentile'], 2),
                "comp_p": round(regime_metrics['comp_percentile'], 2),
                "decay_rate": round(dynamic_thresholds['dynamic_time_decay'], 3),
                "direction": round(current_direction, 4),
                "dir_thresh": round(dir_thresh, 2),
                "structural_trend": structural_trend,
                "trend_5m":         trend_5m,
                "trend_1m":         trend_1m,
            },
            "signal_quality": {
                "balance_entropy": round(entropy_metrics['balance_entropy'], 4),
                "structural_entropy": round(entropy_metrics['structural_entropy'], 4),
                "fvg_entropy": round(entropy_metrics['fvg_entropy'], 4),
                "confidence_score": round(entropy_metrics['confidence_score'], 4),
                "bull_components": {
                    "bos_level":    round(bull_structure['bos_level'], 5) if bull_structure['valid'] else None,
                    "origin":       round(bull_structure['origin'], 5)    if bull_structure['valid'] else None,
                    "midpoint":     round(bull_structure['midpoint'], 5)  if bull_structure['valid'] else None,
                    "displacement": round(bull_disp_norm, 3),
                    "fvg_gradient": round(fvg_grad_bull, 3),
                    "total_weight": round(bull_weight, 3)
                },
                "bear_components": {
                    "bos_level":    round(bear_structure['bos_level'], 5) if bear_structure['valid'] else None,
                    "origin":       round(bear_structure['origin'], 5)    if bear_structure['valid'] else None,
                    "midpoint":     round(bear_structure['midpoint'], 5)  if bear_structure['valid'] else None,
                    "displacement": round(bear_disp_norm, 3),
                    "fvg_gradient": round(fvg_grad_bear, 3),
                    "total_weight": round(bear_weight, 3)
                }
            }
        }

    
            
    def check_entry_rsi_divergence(self, df, pivot_idx, entry_idx, direction, rsi_col="RSI_14"):
        # Safety guards
        if df is None or pivot_idx not in df.index or entry_idx not in df.index:
            return False
        if rsi_col not in df.columns:
            return False

        pivot_price = df.at[pivot_idx, 'low'] if direction == "bullish" else df.at[pivot_idx, 'high']
        entry_price = df.at[entry_idx, 'low'] if direction == "bullish" else df.at[entry_idx, 'high']
        pivot_rsi = df.at[pivot_idx, rsi_col]
        entry_rsi = df.at[entry_idx, rsi_col]

        if direction == "bullish":
            return entry_price < pivot_price and entry_rsi > pivot_rsi
        else:
            return entry_price > pivot_price and entry_rsi < pivot_rsi

    # -------------------------
    # Candlestick helpers (defensive)
    # -------------------------
    def is_pin_bar(self, candle, direction="bullish"):
        # 1. Definitions
        total_range = candle["high"] - candle["low"]
        body_size = abs(candle["open"] - candle["close"])
        
        if total_range == 0:
            return False

        # 2. THE DOJI GUARD 🛡️
        # If body is less than 5% of the range, it's a Doji, not a Pin Bar.
        if (body_size / total_range) < 0.05:
            return False

        # 3. PIN BAR RATIO CHECK
        # The body should not exceed 30% of the total candle range.
        if (body_size / total_range) > 0.30:
            return False

        # 4. DIRECTIONAL POSITIONING
        # Bullish Pin (Hammer): Body must be in the top 1/3rd
        if direction == "bullish":
            # The lowest part of the body must be in the upper 66% of the candle
            body_low = min(candle["open"], candle["close"])
            return body_low > (candle["low"] + (total_range * 0.66))

        # Bearish Pin (Shooting Star): Body must be in the bottom 1/3rd
        else:
            # The highest part of the body must be in the lower 33% of the candle
            body_high = max(candle["open"], candle["close"])
            return body_high < (candle["high"] - (total_range * 0.66))

    
    
          

    def is_inside_bar(self, prev, curr):
        try:
            # Standard definition
            inside = curr["high"] <= prev["high"] and curr["low"] >= prev["low"]
            if not inside: return False
            
            # Robustness: Ensure it's a true 'contraction'
            prev_rng = prev["high"] - prev["low"]
            curr_rng = curr["high"] - curr["low"]
            
            return curr_rng < (0.75 * prev_rng) # Must be at least 25% smaller
        except Exception:
            return False
        
    def is_engulfing(self, prev, curr, direction="bullish"):
        # 1. Body Definitions
        p_body_top = max(prev["open"], prev["close"])
        p_body_bot = min(prev["open"], prev["close"])
        
        c_body_top = max(curr["open"], curr["close"])
        c_body_bot = min(curr["open"], curr["close"])
    
        # 2. DIRECTIONAL LOGIC (Focusing on Body Engulfment)
        if direction == "bullish":
            return (
                curr["close"] > curr["open"] and  # Must be green
                prev["close"] < prev["open"] and  # Prev should ideally be red
                c_body_top > p_body_top and       # Body top higher than prev body top
                c_body_bot < p_body_bot           # Body bot lower than prev body bot
            )
        
        else: # bearish
            return (
                curr["close"] < curr["open"] and  # Must be red
                prev["close"] > prev["open"] and  # Prev should ideally be green
                c_body_top > p_body_top and       # Body top higher
                c_body_bot < p_body_bot           # Body bot lower
            )

  
            
    def is_marubozu(
        self,
        bar: pd.Series,
        direction: str = "bullish",
        wick_ratio: float = 0.15,
        body_ratio: float = 0.55,
        atr: float = None,
        min_atr_multiple: float = 0.3,
    ) -> bool:
        """
        Belt Hold candle detector — renamed is_marubozu so all call sites work unchanged.

        A belt hold is a strong directional candle that:
          - Opens near the extreme in the direction of the move (little or no
            wick on the leading edge)
          - Has a substantial body relative to the total range
          - Closes in the direction of the trade

        This is more practical than a strict marubozu (90% body) on Volatility
        indices where almost every candle has some wick.

        Parameters
        ----------
        wick_ratio      : max allowed leading wick as a fraction of total range.
                          0.15 = leading wick must be <= 15% of the candle range.
                          The trailing wick is unconstrained — price can close
                          anywhere within the body as long as the body is large enough.
        body_ratio      : minimum body size as a fraction of total range.
                          0.55 = body must be at least 55% of the candle range.
        atr             : optional ATR value for magnitude filtering.
        min_atr_multiple: body must be at least this many ATRs to qualify.
                          0.3 = filters out tiny candles that have the right shape
                          but no real momentum behind them.
        """

        if direction not in ("bullish", "bearish"):
            raise ValueError("direction must be 'bullish' or 'bearish'")

        high  = float(bar["high"])
        low   = float(bar["low"])
        open_ = float(bar["open"])
        close = float(bar["close"])

        total_range = high - low
        if total_range <= 1e-9:
            return False

        body_size = abs(close - open_)

        # 1. Direction check — body must close the right way
        if direction == "bullish" and close <= open_:
            return False
        if direction == "bearish" and close >= open_:
            return False

        # 2. Body dominance — must be a meaningful body, not a doji
        if body_size / total_range < body_ratio:
            return False

        # 3. Leading wick check — the edge the candle opens from must be clean.
        #    Bullish belt hold opens near the low  → upper wick is the trailing wick (ok),
        #                                            lower wick is the leading wick (must be small).
        #    Bearish belt hold opens near the high → lower wick is the trailing wick (ok),
        #                                            upper wick is the leading wick (must be small).
        if direction == "bullish":
            leading_wick = open_ - low          # wick below the open
        else:
            leading_wick = high - open_         # wick above the open

        if leading_wick / total_range > wick_ratio:
            return False

        # 4. Magnitude filter — body must have real size relative to ATR.
        #    Prevents tiny correctly-shaped candles from triggering entries.
        if atr is not None and atr > 1e-9 and min_atr_multiple > 0:
            if body_size < atr * min_atr_multiple:
                return False

        return True
                
    async def strategy1m_simplified(self, symbol, api, account):
        """
        A self-contained HFT Strategy that:
        1. Checks Market Regime (Volatility & Liquidity).
        2. Manages PENDING trades (waiting for retracement) with HTF Context approval.
        3. Scans for NEW trades (if none are pending).
        """
        RETRACE_TIMEOUT_1M_BARS = 40
        ATR_MULTIPLIER = 0.5
    
        # --- PHASE 1: PRE-FLIGHT CHECKS ---
        if self.data_1m.empty or self.data_5m.empty:
            return "no signal", "df_empty", None, None
       
#    
#        # --- Liquidity Context ---
#        context = self.check_valid_liquidity_context(
#            self.data_5m,
#            self.data_1m.iloc[-1].close
#        )
#    
        bullish_bias = self.context["bullish"] 
        bearish_bias = self.context["bearish"] 
        signal_type = f"{self.SIGNAL_MSS_RETRACE} MARKET STATE = {self.state}"
    
        is_bullish_zone = bullish_bias 
        is_bearish_zone = bearish_bias 
    
        now_ts = self.data_1m.index[-1]

        # ---- SAFE SNAPSHOT OF MSS ----
        async with self._lock:
            raw_pending = self._pending_mss
            p = raw_pending.copy() if isinstance(raw_pending, dict) else raw_pending

        # ---- IMPULSE PULLBACK STATE (Outlier Management) ----
        async with self._lock:
            pip = getattr(self, "_pending_impulse_pullback", None)
            if pip:
                pip["bars_waited"] += 1
                bars_waited = pip["bars_waited"]
                timeout_bars = pip["timeout_bars"]
            else:
                bars_waited = None
                timeout_bars = None
    
        if pip:
            bar = self.data_1m.iloc[-1]
            if bars_waited > timeout_bars:
                async with self._lock:
                    self._pending_impulse_pullback = None
                return "no signal", "pullback_timeout_expired", None, None
    
            atr_val = self.data_1m['ATR'].iloc[-1]
            tolerance = atr_val * 0.15
            if pip["dir"] == "bullish":
                in_zone = bar['close'] <= pip["pullback_level"] + tolerance
            else:
                in_zone = bar['close'] >= pip["pullback_level"] - tolerance
    
            if in_zone:
                # ---- DISCOUNT / PREMIUM ZONE CHECK (impulse pullback entry) ----
                if pip["dir"] == "bullish":
                    zone_ok = _price_in_zone(bar['close'], self.context.get("bull_zone", {}), "bull")
                else:
                    zone_ok = _price_in_zone(bar['close'], self.context.get("bear_zone", {}), "bear")

                if not zone_ok:
                    return "no signal", "outside_value_zone_pullback", None, None

                buffer = atr_val * ATR_MULTIPLIER
                stop = pip["outlier_bar"]["low"] - buffer if pip["dir"] == "bullish" else pip["outlier_bar"]["high"] + buffer

                try:
                    feats = self._build_features(pip["dir"])
                except Exception as e:
                    print(f"[FEATURES ERROR] {symbol}: {e}")
                    return "no signal", "feature_build_failed", None, None
                feature_vector = [feats.get(f, 0.0) for f in self.feature_names]

                if self.learning_frozen:
                    # Learner degraded — bypass ML gate, let rule-based price action through
                    ml_pass = True
                elif self._learner_gate_ready:
                    try:
                        ml_pass, ml_prob, ml_thresh = self.learner.allow_trade(feats)
                        print(f"[ML] {symbol}: prob={ml_prob:.3f}  threshold={ml_thresh:.3f}  pass={ml_pass}")
                    except Exception as e:
                        traceback.print_exc()
                        print(f"ML Error: {e}")
                        ml_pass = False
                else:
                    # Pre-warm or sub-20 trades — learner hasn't earned blocking rights yet
                    ml_pass = True
                    trades_seen = len(self.learner.recent_results)
                    print(f"[ML] {symbol}: gate not ready ({trades_seen}/20 trades) — MSS pullback passing through ({pip['dir']})")
                    self._blocked_trades.append({
                        "direction":   pip["dir"],
                        "entry_price": float(bar.close),
                        "sl":          stop,
                        "feats":       feats,
                        "bars_elapsed": 0,
                    })

                if ml_pass:
                    tid = None
                    async with self._lock:
                        tid = str(uuid.uuid4())
                        self._open_trades[tid] = {
                            "entry_price": bar.close,
                            "direction": pip["dir"],
                            "stop_loss": stop,
                            "signal_type": f"{self.SIGNAL_MSS_RETRACE}_pullback_after_outlier",
                            "features": feature_vector,
                            **{f: feats.get(f, 0.0) for f in self.feature_names}
                        }
                        self._pending_impulse_pullback = None
                    if tid:
                        return pip["dir"], f"{self.SIGNAL_MSS_RETRACE}_pullback_after_outlier", tid, stop
                    else:
                        return "no signal", "pending_cleared_by_race", None, None
                else:
                    # Clear pending state if ML validation fails
                    async with self._lock:
                        self._pending_impulse_pullback = None
                    return "no signal", "ml_rejected_pullback", None, None
                    
            return "no signal", f"awaiting_50pct_pullback_{bars_waited}/{timeout_bars}", None, None

        # ---- MSS PENDING MANAGEMENT ----
        if p:
            bar = self.data_1m.iloc[-1]

            # --- SAME-DIRECTION 5M MSS LEG REPLACEMENT ---
            # If the 5m context has produced a newer structure in the same
            # direction since this pending state was created, the displacement
            # leg has moved. Replace fib_start / fib_end with the new leg's
            # coordinates so we always wait for a retrace to the correct zone.
            # The created_at is also reset so the timeout runs from the new leg.
            ctx_structure = self.context.get(
                "bull_structure" if p["dir"] == "bullish" else "bear_structure", {}
            )
            ctx_ts          = ctx_structure.get("timestamp")
            pending_created = p.get("created_at")

            if ctx_ts is not None and pending_created is not None and ctx_structure.get("valid"):
                try:
                    ctx_ts_naive = pd.Timestamp(ctx_ts).tz_localize(None) \
                        if getattr(pd.Timestamp(ctx_ts), 'tzinfo', None) is not None \
                        else pd.Timestamp(ctx_ts)
                    pending_ts_naive = pd.Timestamp(pending_created).tz_localize(None) \
                        if getattr(pd.Timestamp(pending_created), 'tzinfo', None) is not None \
                        else pd.Timestamp(pending_created)

                    if ctx_ts_naive > pending_ts_naive:
                        new_fib_start = float(ctx_structure["origin"])
                        new_fib_end   = float(ctx_structure["bos_level"])
                        async with self._lock:
                            if self._pending_mss:
                                self._pending_mss["fib_start"]  = new_fib_start
                                self._pending_mss["fib_end"]    = new_fib_end
                                self._pending_mss["created_at"] = ctx_ts_naive
                        p["fib_start"]  = new_fib_start
                        p["fib_end"]    = new_fib_end
                        p["created_at"] = ctx_ts_naive
                        print(f"[MSS] {symbol}: leg updated — new fib_start={new_fib_start:.5f} fib_end={new_fib_end:.5f} — timeout reset")
                        self._schedule_state_save(symbol)
                except Exception as e:
                    print(f"[MSS LEG UPDATE ERROR] {symbol}: {e}")

            # --- 1M OPPOSITE-DIRECTION MSS INVALIDATION ---
            # A new opposite-direction MSS on the 1m chart means structure has
            # reversed at the entry timeframe — the pending setup is no longer
            # valid regardless of what the 5m bias says.
            # We check the 1m MSS directly here because the pending management
            # block never reaches the signal generation section where 1m MSS
            # is normally scanned.
            try:
                df_1m_mss = self._cached_1m_mss if hasattr(self, '_cached_1m_mss') else identify_market_structure_shift2(self.data_1m)
                opp_col   = "Bearish_Shift" if p["dir"] == "bullish" else "Bullish_Shift"
                opp_1m    = df_1m_mss[df_1m_mss[opp_col] == True]

                if not opp_1m.empty:
                    latest_opp_1m_ts = opp_1m.index[-1]
                    pending_ts_naive = pd.Timestamp(p["created_at"]).tz_localize(None) \
                        if getattr(pd.Timestamp(p["created_at"]), 'tzinfo', None) is not None \
                        else pd.Timestamp(p["created_at"])

                    if latest_opp_1m_ts > pending_ts_naive:
                        async with self._lock:
                            self._pending_mss = None
                        print(f"[MSS] {symbol}: invalidated — opposite 1m MSS at {latest_opp_1m_ts} — pending cleared")
                        return "no signal", "1m_opposite_mss_invalidated", None, None
            except Exception as e:
                print(f"[1M MSS INVALIDATION CHECK ERROR] {symbol}: {e}")

            # --- CONTEXT INVALIDATION GUARD ---
            if (p["dir"] == "bullish" and not is_bullish_zone) or \
               (p["dir"] == "bearish" and not is_bearish_zone):
                async with self._lock:
                    self._pending_mss = None
                return "no signal", f"context_invalidated_{p['dir']}", None, None
    
            if (p["dir"] == "bullish" and bar["low"] < p["fib_start"]) or \
               (p["dir"] == "bearish" and bar["high"] > p["fib_start"]):
                async with self._lock:
                    self._pending_mss = None
                return "no signal", "mss_structure_broken", None, None
    
            elapsed_mins = (now_ts - p["created_at"]).total_seconds() / 60
            if elapsed_mins > p["timeout_mins"]:
                async with self._lock:
                    self._pending_mss = None
                return "no signal", "mss_retrace_expired", None, None
    
            # Update Fib End if price pushes further.
            # The leg_end (fib_end) always tracks the running max-high (bull) or
            # min-low (bear) so the zone midpoint reflects the true displacement
            # extent even as price continues to extend after the MSS candle.
            updated = False
            if p["dir"] == "bullish" and bar["high"] > p["fib_end"]:
                p["fib_end"] = bar["high"]
                updated = True
            elif p["dir"] == "bearish" and bar["low"] < p["fib_end"]:
                p["fib_end"] = bar["low"]
                updated = True
            if updated:
                async with self._lock:
                    if self._pending_mss:
                        self._pending_mss["fib_end"] = p["fib_end"]

                # Recompute zone midpoint from the updated leg and push it into
                # the live context so _price_in_zone always uses the latest bounds.
                new_midpoint = (p["fib_end"] + p["fib_start"]) / 2.0
                if p["dir"] == "bullish":
                    updated_zone = {
                        'zone_low':  p["fib_start"],
                        'zone_high': new_midpoint,
                        'valid': True
                    }
                    self.context["bull_zone"] = updated_zone
                    if self.context.get("bull_structure"):
                        self.context["bull_structure"]["bos_level"] = p["fib_end"]
                        self.context["bull_structure"]["midpoint"]   = new_midpoint
                    zone_label = "Discount (Bull)"
                    zone_low_s  = f"{updated_zone['zone_low']:.5f}"
                    zone_high_s = f"{updated_zone['zone_high']:.5f}"
                else:
                    updated_zone = {
                        'zone_low':  new_midpoint,
                        'zone_high': p["fib_start"],
                        'valid': True
                    }
                    self.context["bear_zone"] = updated_zone
                    if self.context.get("bear_structure"):
                        self.context["bear_structure"]["bos_level"] = p["fib_end"]
                        self.context["bear_structure"]["midpoint"]   = new_midpoint
                    zone_label = "Premium (Bear)"
                    zone_low_s  = f"{updated_zone['zone_low']:.5f}"
                    zone_high_s = f"{updated_zone['zone_high']:.5f}"

                print(f"[ZONE] {symbol}: 1m zone extended — {zone_label} origin={p['fib_start']:.5f} leg={p['fib_end']:.5f} midpoint={new_midpoint:.5f} zone={zone_low_s}→{zone_high_s}")
    
            # Calculate Levels
            if p["dir"] == "bullish":
                fib_trigger = p["fib_end"] - 0.382 * (p["fib_end"] - p["fib_start"])
            else:
                fib_trigger = p["fib_end"] + 0.382 * (p["fib_start"] - p["fib_end"])

            # Pattern Zone Check: Close must be within the 0.382 retracement area
            in_zone = (p["dir"] == "bullish" and bar.close <= fib_trigger) or \
                      (p["dir"] == "bearish" and bar.close >= fib_trigger)

            # Confirmation logic for entries (0.382 zone)
            if in_zone:
                prev_bar = self.data_1m.iloc[-2] if len(self.data_1m) >= 2 else None
                atr_now = float(self.data_1m['ATR'].iloc[-1]) if 'ATR' in self.data_1m.columns else None
                pin = self.is_pin_bar(bar, p["dir"])
                mar = self.is_marubozu(bar, p["dir"], atr=atr_now)
                eng = self.is_engulfing(prev_bar, bar, p["dir"]) if prev_bar is not None else False
    
                if eng or mar or pin:
                    if (p["dir"] == "bullish" and bar.close < p["fib_start"]) or \
                       (p["dir"] == "bearish" and bar.close > p["fib_start"]):
                        eng = mar = pin = False
    
                if not (eng or mar or pin):
                    return "no signal", "awaiting_pattern", None, None

                # Outlier detection logic
                current_range = bar['high'] - bar['low']
                atr_val_current = self.data_1m['ATR'].iloc[-1] if 'ATR' in self.data_1m.columns else 0.0001
                outlier_detected = False
                if atr_val_current > 0:
                    normalized_ranges = (self.data_1m['high'] - self.data_1m['low']) / self.data_1m['ATR']
                    normalized_ranges = normalized_ranges.ffill()
                    mean_norm = normalized_ranges.rolling(window=40, min_periods=20).mean().iloc[-1]
                    std_norm = normalized_ranges.rolling(window=40, min_periods=20).std().iloc[-1]
                    if std_norm > 0 and ((current_range / atr_val_current - mean_norm) / std_norm) > 2.2:
                        outlier_detected = True
                        pullback_level = bar['low'] + 0.50 * current_range if p["dir"] == "bullish" else bar['high'] - 0.50 * current_range
                        async with self._lock:
                            # Added: Clear pending MSS when switching to Impulse Pullback
                            self._pending_mss = None
                            self._pending_impulse_pullback = {
                                "dir": p["dir"], "created_at": now_ts, "outlier_bar": {"high": bar['high'], "low": bar['low'], "close": bar.close},
                                "pullback_level": pullback_level, "timeout_bars": 4, "bars_waited": 0, "status": "waiting_50pct_retrace"
                            }
                        self._schedule_state_save(symbol)
                        return "no signal", "outlier_waiting_50pct", None, None
    
                if not outlier_detected:
                    # ---- DISCOUNT / PREMIUM ZONE CHECK (MSS entry) ----
                    # Confirm the pattern candle's close is inside the structural
                    # leg's value zone before allowing the trade.
                    if p["dir"] == "bullish":
                        zone_ok = _price_in_zone(bar.close, self.context.get("bull_zone", {}), "bull")
                    else:
                        zone_ok = _price_in_zone(bar.close, self.context.get("bear_zone", {}), "bear")

                    if not zone_ok:
                        return "no signal", "outside_value_zone", None, None

                    try:
                        feats = self._build_features(p["dir"])
                    except Exception as e:
                        print(f"[FEATURES ERROR] {symbol}: {e}")
                        return "no signal", "feature_build_failed", None, None
                    feature_vector = [feats.get(f, 0.0) for f in self.feature_names]

                    if self.learning_frozen:
                        # Learner degraded — bypass ML gate, let rule-based price action through
                        ml_pass = True
                    elif self._learner_gate_ready:
                        try:
                            ml_pass, ml_prob, ml_thresh = self.learner.allow_trade(feats)
                            print(f"[ML] {symbol}: prob={ml_prob:.3f}  threshold={ml_thresh:.3f}  pass={ml_pass}")
                        except Exception as e:
                            traceback.print_exc()
                            print(f"ML Error: {e}")
                            ml_pass = False
                    else:
                        # Pre-warm or sub-20 trades — learner hasn't earned blocking rights yet
                        ml_pass = True
                        trades_seen = len(self.learner.recent_results)
                        print(f"[ML] {symbol}: gate not ready ({trades_seen}/20 trades) — MSS retrace passing through ({p['dir']})")
                        self._blocked_trades.append({
                            "direction":    p["dir"],
                            "entry_price":  float(bar["close"]),
                            "sl":           stop_now,
                            "feats":        feats,
                            "bars_elapsed": 0,
                        })
                                                                            
                    if ml_pass:
                        atr_val = self.data_1m['ATR'].iloc[-1]
                        buffer = atr_val * ATR_MULTIPLIER
                        stop = bar["low"] - buffer if p["dir"] == "bullish" else bar["high"] + buffer
                        tid = None
                        async with self._lock:
                            if self._pending_mss:
                                tid = str(uuid.uuid4())
                                self._open_trades[tid] = {"entry_price": bar.close, "direction": p["dir"], "stop_loss": stop, "signal_type": self.SIGNAL_MSS_RETRACE, "features": feature_vector,**{f: feats.get(f, 0.0) for f in self.feature_names}}
                                self._pending_mss = None
                        if tid:
                            return p["dir"], signal_type, tid, stop
                        else:
                            return "no signal", "pending_cleared_by_race", None, None
                    else:
                        # FIX: Clear pending state if ML validation fails
                        async with self._lock:
                            self._pending_mss = None
                        return "no signal", "ml_rejected_mss", None, None
                        
            return "no signal", "awaiting_zone", None, None

        # ---- SIGNAL GENERATION ----
        if not (is_bullish_zone or is_bearish_zone):
            return "no signal", "no_liquidity_zone", None, None
    
        df_mss = self._cached_1m_mss if hasattr(self, '_cached_1m_mss') else identify_market_structure_shift2(self.data_1m)
        if df_mss.empty: return "no signal", "no_mss_data", None, None

        # Normalise data_1m to tz-naive — identify_market_structure_shift2 strips
        # tz internally so Protected_Swing_Time comes back tz-naive. Without this,
        # every index lookup silently fails and returns mss_no_protected_swing.
        data_1m_naive = self.data_1m
        if hasattr(self.data_1m.index, 'tz') and self.data_1m.index.tz is not None:
            data_1m_naive = self.data_1m.copy()
            data_1m_naive.index = data_1m_naive.index.tz_localize(None)
    
        last_row = df_mss.iloc[-1]
    
        if last_row['Bullish_Shift'] and is_bullish_zone:
            protected_time = pd.Timestamp(last_row['Protected_Swing_Time'])
            if pd.isna(protected_time): return "no signal", "mss_no_protected_swing", None, None
            if protected_time.tzinfo is not None: protected_time = protected_time.tz_convert(None)
            if protected_time not in data_1m_naive.index:
                return "no signal", "mss_no_protected_swing", None, None
            mss_ts = df_mss.index[-1]
            df_leg_1m = data_1m_naive.loc[protected_time:mss_ts]
            initial_fib_end = float(df_leg_1m['high'].max())
            async with self._lock:
                self._pending_mss = {"dir": "bullish", "created_at": mss_ts, "fib_start": data_1m_naive.at[protected_time, 'low'], "fib_end": initial_fib_end, "timeout_mins": RETRACE_TIMEOUT_1M_BARS, "status": "waiting_retrace"}
            self._schedule_state_save(symbol)
            return "no signal", "mss_detected_bull", None, None
        elif last_row['Bearish_Shift'] and is_bearish_zone:
            protected_time = pd.Timestamp(last_row['Protected_Swing_Time'])
            if pd.isna(protected_time): return "no signal", "mss_no_protected_swing", None, None
            if protected_time.tzinfo is not None: protected_time = protected_time.tz_convert(None)
            if protected_time not in data_1m_naive.index:
                return "no signal", "mss_no_protected_swing", None, None
            mss_ts = df_mss.index[-1]
            df_leg_1m = data_1m_naive.loc[protected_time:mss_ts]
            initial_fib_end = float(df_leg_1m['low'].min())
            async with self._lock:
                self._pending_mss = {"dir": "bearish", "created_at": mss_ts, "fib_start": data_1m_naive.at[protected_time, 'high'], "fib_end": initial_fib_end, "timeout_mins": RETRACE_TIMEOUT_1M_BARS, "status": "waiting_retrace"}
            self._schedule_state_save(symbol)
            return "no signal", "mss_detected_bear", None, None
    
        return "no signal", "no_conditions_met", None, None

        
    async def _notify(self, message: str, critical: bool = False):
        """
        Gated notify_admin wrapper.
        During tracking (_tracking_active=True), all messages are silenced
        except those explicitly marked critical=True.
        Critical messages bypass the gate (CRITICAL close failures, etc.)
        """
        if self._tracking_active and not critical:
            return
        await notify_admin(message)

    async def check_trade_signal(self, symbol, api, account, df_1m=None, df_5m=None, df_1m_asa=None):
        now = tm.time()
        FIVE_DAYS = 5 * 24 * 60 * 60
        ONE_HOUR = 3600

        # DEGRADATION GUARD — when win rate is below floor, freeze the learner updates.
        # ASA is separately suspended via asa._suspended (set in the degradation guard
        # inside record_trade_result). Rule-based price-action signals remain active.
        if self.learning_frozen:
            print(f"[{symbol}] GATE 1: learning_frozen=True — ML filter updates frozen. Rule-based price-action signals still active.")
        
        # 1. Data Prep
        df_1m = df_1m.copy()
        df_5m = df_5m.copy()
        df_1m = df_1m.iloc[:-1] # Exclude forming candle

        # Evaluate any blocked trades whose 20-bar observation window has elapsed
        await self._evaluate_blocked_trades(symbol, df_1m)
    
        # 2. Model Sync (Simplified)
        # Since 'self' is unique per symbol, we don't need a dictionary key for the symbol
        if not hasattr(self, "_last_model_sync_ts"):
            self._last_model_sync_ts = 0
    
        cooldown = FIVE_DAYS if getattr(self, "model_ready", False) else ONE_HOUR
        time_since_sync = now - self._last_model_sync_ts
    
        if time_since_sync > cooldown:
            self._last_model_sync_ts = now  # stamp immediately — prevents retry storm
            loaded = await self._load_learner(symbol, notify_on_version_change=False)
            self.model_ready = bool(loaded)
            if self.model_ready:
                await notify_admin(f"[SYSTEM] Entry model synchronized for {symbol}")
            # On failure (version mismatch or DB error): _last_model_sync_ts is
            # already set to now so the next retry is exactly ONE_HOUR away.
            # The old pattern of subtracting (FIVE_DAYS - ONE_HOUR) caused the
            # next candle to immediately retry, producing hourly spam.

        # Sync exit learner on the same schedule
        exit_cooldown = FIVE_DAYS if self.exit_model_ready else ONE_HOUR
        time_since_exit_sync = now - self._last_exit_model_sync_ts
        if time_since_exit_sync > exit_cooldown:
            self._last_exit_model_sync_ts = now  # stamp immediately
            exit_loaded = await self._load_exit_learner(symbol, notify_on_version_change=False)
            self.exit_model_ready = bool(exit_loaded)
            if self.exit_model_ready:
                await notify_admin(f"[SYSTEM] Exit model synchronized for {symbol}")
            # Same fix: no timestamp manipulation on failure — natural ONE_HOUR retry.
    
        # 3. Indicators & TA
        df1 = self.clean_tz(compute_indicators(df_1m))
        if len(df1) < 30: # Safe buffer for lookbacks
            print(f"[{symbol}] GATE 3 BLOCKED: insufficient_data — only {len(df1)} 1m bars (need 30).")
            return "no signal", "insufficient_data", None, None
    
        df_5m = self.clean_tz(compute_indicators(df_5m))
        if len(df_5m) < 30:
            print(f"[{symbol}] GATE 3 BLOCKED: insufficient_5m_data — only {len(df_5m)} 5m bars (need 30).")
            return "no signal", "insufficient_5m_data", None, None
    
        df1 = identify_swing_points(df1)
        self.data_1m = df1 # Store for fallback strategy
        
        df_5m = identify_swing_points(df_5m)
        df_5m = identify_fvg(df_5m)
        self.data_5m = df_5m # Store for fallback strategy
                # ---- ASA LIVE UPDATE + SIGNAL ----
        # Update on every candle close (trains on bar 20 positions ago).
        # Pass the full 5000-bar df for the retry path; signal df1 (2000 bars) is used for live partial_fit.
        # df_1m_asa must have indicators computed — it comes raw from get_hybrid_df.
        if df_1m_asa is not None:
            asa_1m = self.clean_tz(compute_indicators(df_1m_asa))
            asa_1m = identify_swing_points(asa_1m)
        else:
            asa_1m = df1
        self.asa.update_live(df1, df_5m, df_1m_full=asa_1m)

        # Persist ASA to MongoDB every 50 live updates,
        # OR immediately if the escalation system flagged a cold-start success.
        self._asa_update_count = getattr(self, "_asa_update_count", 0) + 1
        _needs_save = getattr(self.asa, "_needs_immediate_save", False)
        if _needs_save and self.asa.model_ready:
            self.asa._needs_immediate_save = False
            print(f"[ASA] {symbol}: immediate post-cold-start DB save triggered.")
            asyncio.create_task(self._save_asa(symbol))
        elif self._asa_update_count % 50 == 0 and self.asa.model_ready:
            asyncio.create_task(self._save_asa(symbol))
      
 
    
#        
#        bull = df_5m.close.iloc[-2] > df_5m.ema100.iloc[-2]
#        bear = df_5m.close.iloc[-2] < df_5m.ema100.iloc[-2]
#        
        
    
        # 4. Context Check
        curr = df1.iloc[-1]
        prev = df1.iloc[-2]
        
        # Passing None for desired_dir as per your logic
        self.context = self.check_valid_liquidity_context(df_5m, curr["close"], df_1m=df1, desired_dir=None)

        # ── MSS RESULT CACHE ────────────────────────────────────────────────
        # identify_market_structure_shift2 iterates all swing points (O(n)) —
        # calling it multiple times per bar is wasteful.  Compute each once here
        # and reuse the result throughout check_signal for the same candle close.
        _current_1m_ts = df1.index[-1]
        _current_5m_ts = df_5m.index[-1]

        # 1m MSS — computed once; reused by strategy1m_simplified pending-MSS
        # invalidation check and the new-signal detection block below.
        if getattr(self, "_cached_1m_mss_ts", None) != _current_1m_ts:
            self._cached_1m_mss    = identify_market_structure_shift2(df1)
            self._cached_1m_mss_ts = _current_1m_ts

        # 5m MSS — computed once; reused by check_valid_liquidity_context zone
        # building and the sweep-invalidation guard.
        if getattr(self, "_cached_5m_mss_ts", None) != _current_5m_ts:
            self._cached_5m_mss    = identify_market_structure_shift2(df_5m)
            self._cached_5m_mss_ts = _current_5m_ts

        df_mss_1m_cached = self._cached_1m_mss
        df_mss_5m_cached = self._cached_5m_mss

        # -------------------------------------------------------
        # 4a. 5M Discount / Premium Zone — Direct MSS Calculation
        #     Mirrors strategy1m_simplified: use Protected_Swing_Time
        #     from identify_market_structure_shift2(df_5m) to get the
        #     protected swing point as origin, and the max-high / min-low
        #     since the MSS candle as the leg_end.  This ensures the
        #     midpoint is anchored to the true peak of the displacement
        #     move rather than any stale swing-point price.
        # -------------------------------------------------------
        try:
            df_5m_mss = df_mss_5m_cached

            # Normalise df_5m index to tz-naive — identify_market_structure_shift2
            # strips tz internally so Protected_Swing_Time comes back tz-naive.
            # Without this every index lookup silently fails (same fix as strategy1m_simplified).
            df_5m_naive = df_5m
            if hasattr(df_5m.index, 'tz') and df_5m.index.tz is not None:
                df_5m_naive = df_5m.copy()
                df_5m_naive.index = df_5m_naive.index.tz_localize(None)

            # Mirrors strategy1m_simplified exactly — read the last bar once,
            # determine which direction the MSS fired (if any), build that zone.
            bull_structure_5m = bull_zone_5m = None
            bear_structure_5m = bear_zone_5m = None

            # Use iloc[-2] — the last CONFIRMED CLOSED 5m candle.
            # iloc[-1] is the forming candle whose high/low/close are incomplete.
            # Reading it would build zones from unfinished price data and overwrite
            # the correct zones System 1 (check_valid_liquidity_context) just calculated.
            last_row_5m = df_5m_mss.iloc[-2]
            mss_ts      = df_5m_mss.index[-2]

            if last_row_5m['Bullish_Shift']:
                side      = 'bull'
                price_col = 'low'
                leg_col   = 'high'
            elif last_row_5m['Bearish_Shift']:
                side      = 'bear'
                price_col = 'high'
                leg_col   = 'low'
            else:
                side = None

            if side is not None:
                protected_time = pd.Timestamp(last_row_5m['Protected_Swing_Time'])

                if not pd.isna(protected_time):
                    if protected_time.tzinfo is not None:
                        protected_time = protected_time.tz_convert(None)

                    if protected_time in df_5m_naive.index:
                        fib_start = float(df_5m_naive.at[protected_time, price_col])
                        df_leg    = df_5m_naive.loc[protected_time:mss_ts]
                        fib_end   = float(df_leg[leg_col].max()) if side == 'bull' else float(df_leg[leg_col].min())
                        midpoint  = (fib_end + fib_start) / 2.0

                        structure = {
                            'bos_level': fib_end,
                            'origin':    fib_start,
                            'midpoint':  midpoint,
                            'timestamp': mss_ts,
                            'valid':     True,
                        }
                        zone = _calculate_discount_premium_zone(structure, side)

                        if side == 'bull':
                            bull_structure_5m, bull_zone_5m = structure, zone
                        else:
                            bear_structure_5m, bear_zone_5m = structure, zone

            # Pull the active zones from context (already updated by System 1
            # and/or the new MSS anchor above)
            ctx_bull_zone = self.context.get("bull_zone") or {}
            ctx_bear_zone = self.context.get("bear_zone") or {}
            ctx_bull_str  = self.context.get("bull_structure") or {}
            ctx_bear_str  = self.context.get("bear_structure") or {}

            # Override with freshly built zones if MSS fired this bar
            if bull_zone_5m is not None:
                ctx_bull_zone = bull_zone_5m
                ctx_bull_str  = bull_structure_5m
            if bear_zone_5m is not None:
                ctx_bear_zone = bear_zone_5m
                ctx_bear_str  = bear_structure_5m

            bull_valid = ctx_bull_zone.get("valid", False)
            bear_valid = ctx_bear_zone.get("valid", False)

            if bull_valid or bear_valid:
                print(f"[ZONE] {symbol}: 5m zone update — bull_valid={bull_valid} bear_valid={bear_valid}")

            # Overwrite the context zones with the freshly computed 5m MSS zones
            # so that every zone check in this call (Gate 6E, strategy1m_simplified,
            # and impulse-pullback) all use the correct prices.
            if bull_zone_5m is not None:
                self.context["bull_zone"]      = bull_zone_5m
            if bear_zone_5m is not None:
                self.context["bear_zone"]      = bear_zone_5m
            if bull_structure_5m is not None:
                self.context["bull_structure"] = bull_structure_5m
            if bear_structure_5m is not None:
                self.context["bear_structure"] = bear_structure_5m

        except Exception as _zone_err:
            print(f"[{symbol}] 5M zone rebuild error (falling back to context zones): {_zone_err}")

        bullish_bias = self.context["bullish"]
        bearish_bias = self.context["bearish"] 
        structural_bias = self.context["structural_bias"]   
        self.state = self.context["regime_info"]["state"]   
        self.direction = self.context["regime_info"]["direction"]           
        signal_type = f"{self.SIGNAL_1M_SWEEP} MARKET STATE = {self.state}"
       
        
        print(f"""
        {symbol} 
        
        STRUCTURAL BIAS ={structural_bias:.2f},     
        ENTROPY={self.context['entropy']:.2f}, 
        BULLISH = {bullish_bias}
        BEARISH ={bearish_bias}, 
        STATE = {self.state} 
        DIRECTION = {self.direction}""") 
        
        print(f"{symbol} | pending_sweep={self._pending_sweep} | frozen={self.learning_frozen}")

        structural_trend = self.context["regime_info"]["structural_trend"]
        trend_5m         = self.context["regime_info"]["trend_5m"]
        trend_1m         = self.context["regime_info"]["trend_1m"]
        if structural_trend == "bullish":
            bz = self.context.get('bull_zone', {})
            bz_low  = f"{bz['zone_low']:.5f}"  if bz.get('zone_low')  is not None else "N/A"
            bz_high = f"{bz['zone_high']:.5f}" if bz.get('zone_high') is not None else "N/A"
            zone_line = f"Discount Zone — Low: {bz_low} | High: {bz_high}"
        elif structural_trend == "bearish":
            bz = self.context.get('bear_zone', {})
            bz_low  = f"{bz['zone_low']:.5f}"  if bz.get('zone_low')  is not None else "N/A"
            bz_high = f"{bz['zone_high']:.5f}" if bz.get('zone_high') is not None else "N/A"
            zone_line = f"Premium Zone — Low: {bz_low} | High: {bz_high}"
        else:
            bull_z = self.context.get('bull_zone', {})
            bear_z = self.context.get('bear_zone', {})
            bull_low  = f"{bull_z['zone_low']:.5f}"  if bull_z.get('zone_low')  is not None else "N/A"
            bull_high = f"{bull_z['zone_high']:.5f}" if bull_z.get('zone_high') is not None else "N/A"
            bear_low  = f"{bear_z['zone_low']:.5f}"  if bear_z.get('zone_low')  is not None else "N/A"
            bear_high = f"{bear_z['zone_high']:.5f}" if bear_z.get('zone_high') is not None else "N/A"
            zone_line = (
                f"Discount Zone — Low: {bull_low} | High: {bull_high} | "
                f"Premium Zone — Low: {bear_low} | High: {bear_high}"
            )
        print(
            f"[{symbol}] GATE 4 — CONTEXT | "
            f"Trend 5m: {trend_5m} | Trend 1m: {trend_1m} | Combined: {structural_trend} | "
            f"BULL={bullish_bias} | BEAR={bearish_bias} | "
            f"Bias: {structural_bias:.2f} | Entropy: {self.context['entropy']:.2f} | "
            f"State: {self.state} | Pending: {self._pending_sweep} | Frozen: {self.learning_frozen}\n"
            f"{zone_line}"
        )

        swings_lo = df1[df1["Swing_Low"]]
        swings_hi = df1[df1["Swing_High"]]
    
        # ==============================
        # 5. PENDING SWEEP INITIALIZATION
        # ==============================
        # BUG FIX: was if/elif which meant bearish sweep was never checked when
        # swing lows existed on the chart. Now both are independent if blocks so
        # bullish and bearish sweeps are always evaluated on every bar.
        # If both trigger simultaneously, bullish takes priority (bias decides).
        if not self._pending_sweep:
            if not swings_lo.empty:
                last_lo_idx = swings_lo.index.max()
                pivot_price = swings_lo.at[last_lo_idx, "low"]

                # Bullish Sweep: Price dipped below pivot but closed above
                if curr["low"] < pivot_price and curr["close"] > pivot_price and bullish_bias:
                    self._pending_sweep = "bullish"
                    self._pending_pivot_idx = last_lo_idx
                    self._pending_pivot_price = pivot_price
                    self._pending_is_pin_bar = bool(self.is_pin_bar(curr, "bullish"))
                    self._pending_sweep_time = now
                    print(f"[{symbol}] GATE 5 — BULLISH SWEEP DETECTED | Pivot Low: {pivot_price:.5f} | Close: {curr['close']:.5f} | Pin Bar: {self._pending_is_pin_bar}")
                    self._schedule_state_save(symbol)
                else:
                    reasons = []
                    if not (curr["low"] < pivot_price): reasons.append(f"low {curr['low']:.5f} did NOT wick below pivot {pivot_price:.5f}")
                    if not (curr["close"] > pivot_price): reasons.append(f"close {curr['close']:.5f} did NOT close above pivot")
                    if not bullish_bias: reasons.append("bullish_bias=False")
                    print(f"[{symbol}] GATE 5 — No bullish sweep: {' | '.join(reasons)}")

            if not swings_hi.empty and not self._pending_sweep:
                last_hi_idx = swings_hi.index.max()
                pivot_price = swings_hi.at[last_hi_idx, "high"]

                # Bearish Sweep: Price spiked above pivot but closed below
                if curr["high"] > pivot_price and curr["close"] < pivot_price and bearish_bias:
                    self._pending_sweep = "bearish"
                    self._pending_pivot_idx = last_hi_idx
                    self._pending_pivot_price = pivot_price
                    self._pending_is_pin_bar = bool(self.is_pin_bar(curr, "bearish"))
                    self._pending_sweep_time = now
                    print(f"[{symbol}] GATE 5 — BEARISH SWEEP DETECTED | Pivot High: {pivot_price:.5f} | Close: {curr['close']:.5f} | Pin Bar: {self._pending_is_pin_bar}")
                    self._schedule_state_save(symbol)
                else:
                    reasons = []
                    if not (curr["high"] > pivot_price): reasons.append(f"high {curr['high']:.5f} did NOT wick above pivot {pivot_price:.5f}")
                    if not (curr["close"] < pivot_price): reasons.append(f"close {curr['close']:.5f} did NOT close below pivot")
                    if not bearish_bias: reasons.append("bearish_bias=False")
                    print(f"[{symbol}] GATE 5 — No bearish sweep: {' | '.join(reasons)}")
    
        # =========================
        # 6. TRADE EXECUTION BLOCK
        # =========================
        if self._pending_sweep:
            direction = self._pending_sweep
            pivot_price = self._pending_pivot_price
            pivot_idx = self._pending_pivot_idx

            # --- MSS INVALIDATION CHECK ---
            # If a new MSS has fired in the opposite direction on 5m since
            # the sweep was detected, the structure has changed — clear and reset.
            df_mss_check = df_mss_5m_cached
            if direction == "bullish":
                opp_shifts = df_mss_check[df_mss_check['Bearish_Shift'] == True]
            else:
                opp_shifts = df_mss_check[df_mss_check['Bullish_Shift'] == True]

            sweep_time = getattr(self, '_pending_sweep_time', None)
            if sweep_time is not None and not opp_shifts.empty:
                latest_opp_ts = opp_shifts.index[-1]
                # Convert sweep_time (unix) to comparable timestamp
                sweep_dt = pd.Timestamp(sweep_time, unit='s').tz_localize(df_5m.index.tz) if df_5m.index.tz is not None else pd.Timestamp(sweep_time, unit='s')
                if latest_opp_ts >= sweep_dt:
                    self._pending_sweep = None
                    print(f"[{symbol}] SWEEP INVALIDATED: opposite 5m MSS at {latest_opp_ts} | dir={direction}")
                    return "no signal", "mss_invalidated_sweep", None, None

            # --- SAME-DIRECTION 5M MSS ZONE UPDATE ---
            # If the 5m context has a newer same-direction structure since the
            # sweep was detected, the discount/premium zone has shifted to a
            # new leg. Advance _pending_sweep_time to the new MSS so that the
            # opposite-MSS guard and Gate 6E zone check both reference the
            # correct, up-to-date zone.
            ctx_structure = self.context.get(
                "bull_structure" if direction == "bullish" else "bear_structure", {}
            )
            ctx_ts = ctx_structure.get("timestamp")
            if sweep_time is not None and ctx_ts is not None and ctx_structure.get("valid"):
                try:
                    ctx_ts_naive = pd.Timestamp(ctx_ts).tz_localize(None) \
                        if getattr(pd.Timestamp(ctx_ts), 'tzinfo', None) is not None \
                        else pd.Timestamp(ctx_ts)
                    sweep_dt_naive = pd.Timestamp(sweep_time, unit='s')

                    if ctx_ts_naive > sweep_dt_naive:
                        self._pending_sweep_time = ctx_ts_naive.timestamp()
                        # Compute the actual zone boundaries from the updated structure
                        updated_zone = _calculate_discount_premium_zone(ctx_structure, 'bull' if direction == 'bullish' else 'bear')
                        upd_low  = updated_zone.get('zone_low')
                        upd_high = updated_zone.get('zone_high')
                        upd_low_str  = f"{upd_low:.5f}"  if upd_low  is not None else "N/A"
                        upd_high_str = f"{upd_high:.5f}" if upd_high is not None else "N/A"
                        zone_label = "Discount" if direction == "bullish" else "Premium"
                        print(f"[{symbol}] SWEEP ZONE UPDATED: new 5m MSS | {zone_label} Zone Low={upd_low_str} High={upd_high_str} | origin={ctx_structure['origin']:.5f} midpoint={ctx_structure['midpoint']:.5f}")
                        self._schedule_state_save(symbol)
                except Exception as e:
                    print(f"[SWEEP ZONE UPDATE ERROR] {symbol}: {e}")

            # --- 1M OPPOSITE-DIRECTION MSS INVALIDATION ---
            # If a new opposite-direction MSS has fired on the 1m chart since
            # the sweep was detected, entry-level structure has reversed.
            # Clear the pending sweep — the setup is no longer valid.
            try:
                df_1m_mss = self._cached_1m_mss if hasattr(self, '_cached_1m_mss') else identify_market_structure_shift2(self.data_1m)
                opp_col   = "Bearish_Shift" if direction == "bullish" else "Bullish_Shift"
                opp_1m    = df_1m_mss[df_1m_mss[opp_col] == True]

                if sweep_time is not None and not opp_1m.empty:
                    latest_opp_1m_ts  = opp_1m.index[-1]
                    sweep_dt_1m = pd.Timestamp(sweep_time, unit='s').tz_localize(
                        df1.index.tz if df1.index.tz is not None else None
                    )
                    if latest_opp_1m_ts >= sweep_dt_1m:
                        self._pending_sweep = None
                        print(f"[{symbol}] SWEEP INVALIDATED: opposite 1m MSS at {latest_opp_1m_ts} | dir={direction}")
                        return "no signal", "1m_opposite_mss_invalidated_sweep", None, None
            except Exception as e:
                print(f"[SWEEP 1M MSS CHECK ERROR] {symbol}: {e}")

            # A. Pivot Integrity Check
            if pivot_idx not in df1.index:
                self._pending_sweep = None
                print(f"[{symbol}] GATE 6A BLOCKED: pivot_missing — sweep pivot no longer in data. Resetting.")
                return "no signal", "pivot_missing", None, None
    
#            # B. Context Validation
#            if (direction == "bullish" ) or \
#               (direction == "bearish" and structural_dir != "bear") or has_conflict:
#                self._pending_sweep = None
#                return "no signal", "context_invalidated", None, None
    
            # C. Expiration Check
            # Using index location is safe here because pivot_idx is in df1.index
            pivot_pos = df1.index.get_loc(pivot_idx)
            curr_pos = df1.index.get_loc(curr.name)
    
            if curr_pos - pivot_pos > 10:
                self._pending_sweep = None
                print(f"[{symbol}] GATE 6C BLOCKED: pending_expired — sweep was {curr_pos - pivot_pos} bars ago (max 10). Resetting.")
                return "no signal", "pending_expired", None, None
    
            entry_price = curr["close"]
            trigger_trade = False
            raw_sl = 0.0
    
            # ---- D. TRIGGER LOGIC ----
            
            # Case 1: Pin Bar Confirmation
            if self._pending_is_pin_bar:
                is_confirming = (
                    (direction == "bullish" and curr["close"] > curr["open"] and curr["close"] > pivot_price) or
                    (direction == "bearish" and curr["close"] < curr["open"] and curr["close"] < pivot_price)
                )
                # Ensure we don't trade the pivot candle itself (wait at least 1 bar)
                if is_confirming: #and (curr_pos - pivot_pos >= 1):
                    trigger_trade = True
                    raw_sl = curr["low"] if direction == "bullish" else curr["high"]
                    print(f"[{symbol}] GATE 6D — PIN BAR CONFIRMED ({direction}) | Close: {curr['close']:.5f} | Pivot: {pivot_price:.5f} | SL: {raw_sl:.5f}")
                else:
                    print(
                        f"[{symbol}] GATE 6D BLOCKED — Pin bar NOT confirming ({direction}) | "
                        f"Close: {curr['close']:.5f} | Open: {curr['open']:.5f} | Pivot: {pivot_price:.5f}"
                    )
    
            # Case 2: Engulfing / Marubozu

            else:
                atr_now = float(self.data_1m['ATR'].iloc[-1]) if 'ATR' in self.data_1m.columns else None
                mar = self.is_marubozu(curr, direction, atr=atr_now)
                pattern_valid = (self.is_engulfing(prev, curr, direction) or mar)
                close_valid = (
                    (direction == "bullish" and curr["close"] > pivot_price) or
                    (direction == "bearish" and curr["close"] < pivot_price)
                )
                
                if pattern_valid and close_valid:
                    trigger_trade = True
                    raw_sl = curr["low"] if direction == "bullish" else curr["high"]
                    print(f"[{symbol}] GATE 6D — PATTERN CONFIRMED ({direction}) | Engulfing={self.is_engulfing(prev, curr, direction)} Marubozu={mar} | Close: {curr['close']:.5f} Pivot: {pivot_price:.5f} SL: {raw_sl:.5f}")
                else:
                    print(
                        f"[{symbol}] GATE 6D BLOCKED — No pattern ({direction}) | "
                        f"Engulfing={self.is_engulfing(prev, curr, direction)} | Marubozu={mar} | close_valid={close_valid} | "
                        f"ATR: {f'{atr_now:.5f}' if atr_now else 'N/A'} | Close: {curr['close']:.5f} | Pivot: {pivot_price:.5f}"
                    )
    
            # ---- E. DISCOUNT / PREMIUM ZONE CHECK ----
            # Use the structural leg from context to confirm entry is at value.
            # Bullish entries must be in discount (lower 50% of BOS leg).
            # Bearish entries must be in premium (upper 50% of BOS leg).
            if trigger_trade:
                if direction == "bullish":
                    zone_ok = _price_in_zone(entry_price, self.context.get("bull_zone", {}), "bull")
                    zone_info = self.context.get("bull_zone", {})
                else:
                    zone_ok = _price_in_zone(entry_price, self.context.get("bear_zone", {}), "bear")
                    zone_info = self.context.get("bear_zone", {})

                if not zone_ok:
                    # Entry is outside the value zone — skip but keep pending state alive
                    trigger_trade = False
                    zone_label = "Discount" if direction == "bullish" else "Premium"
                    z_low  = zone_info.get('zone_low')
                    z_high = zone_info.get('zone_high')
                    z_low_str  = f"{z_low:.5f}"  if z_low  is not None else "N/A"
                    z_high_str = f"{z_high:.5f}" if z_high is not None else "N/A"
                    print(f"[{symbol}] GATE 6E BLOCKED: price NOT in {zone_label} zone | Entry: {entry_price:.5f} | Zone: {z_low_str}–{z_high_str}")
                else:
                    zone_label = "Discount" if direction == "bullish" else "Premium"
                    z_low  = zone_info.get('zone_low')
                    z_high = zone_info.get('zone_high')
                    z_low_str  = f"{z_low:.5f}"  if z_low  is not None else "N/A"
                    z_high_str = f"{z_high:.5f}" if z_high is not None else "N/A"
                    print(f"[{symbol}] GATE 6E PASSED: price in {zone_label} zone | Entry: {entry_price:.5f} | Zone: {z_low_str}–{z_high_str}")

            # ---- F. ML VALIDATION & EXECUTION ----
            if trigger_trade:
                try:
                    feats = self._build_features(direction)
                except Exception as e:
                    print(f"[FEATURES ERROR] {symbol}: {e}")
                    self._pending_sweep = None
                    print(f"[{symbol}] GATE 6F BLOCKED: feature_build_failed — {e}. Resetting sweep.")
                    return "no signal", "feature_build_failed", None, None
                f_vector = [feats.get(f, 0.0) for f in self.feature_names]

                if self.learning_frozen:
                    # Learner degraded — bypass ML gate, let rule-based price action through
                    ml_pass = True
                    print(f"[{symbol}] GATE 6F: ML frozen — rule-based signal passing through ({direction})")
                elif self._learner_gate_ready:
                    try:
                        ml_pass, ml_prob, ml_thresh = self.learner.allow_trade(feats)
                        print(f"[ML] {symbol}: prob={ml_prob:.3f}  threshold={ml_thresh:.3f}  pass={ml_pass}")
                        if not ml_pass:
                            print(
                                f"[{symbol}] GATE 6F BLOCKED: ML filter rejected trade | "
                                f"Probability: {ml_prob:.3f} < Threshold: {ml_thresh:.3f} | "
                                f"Direction: {direction} | Entry: {entry_price:.5f}"
                            )
                    except Exception as e:
                        traceback.print_exc()
                        print(f"ML Error: {e}")
                        ml_pass = False  # Do not trade if ML fails
                else:
                    # Pre-warm or sub-20 trades — learner hasn't earned blocking rights yet
                    ml_pass = True
                    trades_seen = len(self.learner.recent_results)
                    print(f"[{symbol}] GATE 6F: ML not gate-ready ({trades_seen}/20 trades) — sweep signal passing through ({direction})")
                    self._blocked_trades.append({
                        "direction":    direction,
                        "entry_price":  entry_price,
                        "sl":           raw_sl,
                        "feats":        feats,
                        "bars_elapsed": 0,
                    })
            
    
                if ml_pass:
                    tid = str(uuid.uuid4())
                    async with self._lock:
                        self._open_trades[tid] = {
                            "entry_price": entry_price,
                            "stop_loss": raw_sl,
                            "direction": direction,
                            "signal_type": signal_type,
                            "features": f_vector,
                            **{f: feats.get(f, 0.0) for f in self.feature_names}
                        }
                        # IMPORTANT: Reset pending state so we don't trigger again on the same candle
                        self._pending_sweep = None
                    await self._notify(
                        f"🚀 [{symbol}] ALL GATES PASSED — TRADE FIRED!\n"
                        f"Direction: {direction} | Entry: {entry_price:.5f} | SL: {raw_sl:.5f}\n"
                        f"Signal: {signal_type} | Trade ID: {tid}"
                    )
                    return direction, signal_type, tid, raw_sl
    
        # -------------------------------
        # FALLBACK STRATEGY
        # -------------------------------
        # Falls back to MSS logic if no Sweep logic triggered
        dir, reason, tid, stop_loss = await self.strategy1m_simplified(symbol, api, account)



        # Only query ASA for a new signal if rule-based found nothing.
        # ASA is gated by its own _suspended flag (set by revalidation / degradation guard).
        # learning_frozen belongs to the entry learner and should not block ASA —
        # they are independent models with independent health checks.
        if dir == "no signal" and self.asa.model_ready and not self.asa._suspended:
            asa_dir, asa_conf, asa_sl = self.asa.get_signal(df1, df_5m)

            if asa_dir is not None and asa_conf > 0.0:
                entry_price  = float(df1["close"].iloc[-1])   # last closed bar — forming candle already stripped at top of check_trade_signal
                atr_now      = float(df1["ATR"].iloc[-1]) if "ATR" in df1.columns else None   # same bar as SL calc
                sl_dist      = abs(entry_price - asa_sl) if asa_sl else None
                sl_dist_str  = f"{sl_dist:.5f}" if sl_dist is not None else "N/A"
                sl_str       = f"{asa_sl:.5f}" if asa_sl else "N/A"
                atr_str      = f"{atr_now:.5f}" if atr_now else "N/A"
                mae_bull     = len(self.asa._mae_bull)
                mae_bear     = len(self.asa._mae_bear)
                thresh       = self.asa._confidence_threshold

                # ── ASA DOES NOT GO THROUGH THE RULE-BASED ENTRY LEARNER ────────
                # The rule-based entry learner (12 features, SGD logistic) gates
                # sweep and MSS signals. ASA has its own independent quality stack:
                #   1. GaussianNB holdout validation (must beat HOLDOUT_MIN_ACCURACY on real setups)
                #   2. Per-symbol calibrated confidence threshold (tuned on holdout F1)
                #   3. Three-phase ensemble with agreement gating
                #   4. Periodic revalidation — suspends signals on drift
                #   5. Degradation guard — suspended via win-rate collapse
                # Running a second 12-feature SGD gate whose threshold is calibrated
                # against all signal types (sweeps + MSS + ASA mixed) introduces
                # mismatched feature-space noise and can block valid ASA signals that
                # the rule-based learner has never seen a regime equivalent for.
                # ASA signals pass on their own validated confidence alone.
                try:
                    asa_feats = self._build_features(asa_dir)
                except Exception as e:
                    print(f"[ASA FEATURES ERROR] {symbol}: {e}")
                    return dir, reason, tid, stop_loss

                live_upd = getattr(self.asa, "_live_updates_since_batch", 0)
                pac_rdy  = getattr(self.asa, "_pac_ready", False)
                if live_upd < 200 or not pac_rdy:
                    # Phase 1: ET primary + GNB + SVM + LR confluence — all four required
                    sig_phase = "ET+GNB+SVM+LR-confluence"
                elif live_upd < 400:
                    sig_phase = "Guardian+ET+PAC+SVM+LR"
                else:
                    sig_phase = "PAC+SGD+ET+SVM+LR"

                ml_pass = True   # ASA confidence threshold is the sole gate
                await self._notify(
                    f"🤖 [ASA] Signal — {symbol}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"{'📈' if asa_dir == 'bullish' else '📉'} Direction  : {asa_dir.upper()}\n"
                    f"🎯 Confidence : {asa_conf:.1%} (threshold={thresh:.2f})\n"
                    f"🧠 Phase      : {sig_phase}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"💰 Entry       : {entry_price:.5f}\n"
                    f"🛑 Stop Loss   : {sl_str} (dist={sl_dist_str})\n"
                    f"📏 ATR         : {atr_str}\n"
                    f"📊 MAE Pool    : Bull={mae_bull} | Bear={mae_bear}\n"
                    f"🔄 Live Updates: {self.asa._live_update_count}"
                )

                if ml_pass:
                    tid = str(uuid.uuid4())
                    f_vector = [asa_feats.get(f, 0.0) for f in self.feature_names]
                    _atr_now = float(df1["ATR"].iloc[-1]) if "ATR" in df1.columns else 0.0
                    # Store ASA feature vector separately under "asa_features" key.
                    # self.feature_names has 12 rule-based features; quality classifier
                    # needs AutonomousStrategyAgent.FEATURE_NAMES (37 ASA features).
                    # Mixing them produces a 12-value vector of zeros at quality training time.
                    _asa_f_vector = [asa_feats.get(f, 0.0) for f in AutonomousStrategyAgent.FEATURE_NAMES]
                    async with self._lock:
                        self._open_trades[tid] = {
                            "entry_price":  float(df1["close"].iloc[-1]),
                            "stop_loss":    asa_sl,
                            "direction":    asa_dir,
                            "signal_type":  f"ASA [{sig_phase}] conf={asa_conf:.3f}",
                            "features":     f_vector,
                            "asa_features": _asa_f_vector,   # 37-dim — for quality clf buffer
                            "atr_at_entry": _atr_now,
                            # Snapshot dominant HMM regime at entry — used by regime
                            # outcome tracker to learn which regimes are profitable.
                            "hmm_regime_at_entry": self.asa._get_dominant_regime(),
                            **{f: asa_feats.get(f, 0.0) for f in self.feature_names}
                        }
                    return asa_dir, f"ASA conf={asa_conf:.3f}", tid, asa_sl

        return dir, reason, tid, stop_loss



    # -------------------------
    # Feature builder (hardened)
    # -------------------------
    def _build_features(self, direction):
        df1 = self.data_1m
        n = 21

        if df1 is None or len(df1) < n + 1:
            raise ValueError("Not enough data for feature build")

        required = ["ATR", "RSI_14", "ADX", "high", "low", "open", "close"]
        for col in required:
            if col not in df1.columns:
                raise ValueError(f"Missing column for features: {col}")

    
        curr = df1.iloc[-1]
        prev = df1.iloc[-2]   

        ts = df1.index[-1]
        t_norm = (ts.hour * 60 + ts.minute) / 1440.0
        atr_m = df1["ATR"].rolling(n, min_periods=1).mean().iloc[-1]
        atr_s = max(df1["ATR"].rolling(n, min_periods=1).std().iloc[-1] or 1e-6, 1e-6)
        atr_dev = (df1["ATR"].iloc[-1] - atr_m) / atr_s
        rsi_series = df1["RSI_14"].iloc[-n-1:-1]
        rsi_mean = rsi_series.mean() if not rsi_series.isna().all() else df1["RSI_14"].iloc[-1]
        rsi_dev = df1["RSI_14"].iloc[-1] - rsi_mean
        

        feats = {
            "adx_1m": df1["ADX"].iloc[-1] if len(df1) >= 2 else df1["ADX"].iloc[-1],
            "atr_dev_1m": atr_dev,
            "rsi_dev_1m": rsi_dev,
            "sin_time": math.sin(2 * math.pi * t_norm),
            "cos_time": math.cos(2 * math.pi * t_norm),
        }

        feats["is_bullish_engulfing"] = int(self.is_engulfing(prev, curr, "bullish"))
        feats["is_bearish_engulfing"] = int(self.is_engulfing(prev, curr, "bearish"))
    
        feats["is_pin_bar"] = int(self.is_pin_bar(curr, "bullish") or self.is_pin_bar(curr, "bearish"))
        feats["direction"] = 1 if direction == "bullish" else 0
        if self.context is not None:
            feats["structural_bias"] = self.context.get("structural_bias", 0.0)
            feats["entropy"]         = self.context.get("entropy", 1.0)
            feats["atr_percentile"]  = self.context["regime_info"].get("atr_p", 0.5)      
    

        return feats

    async def _evaluate_blocked_trades(self, symbol: str, df_1m: pd.DataFrame):
        """
        Called every candle close. Iterates _blocked_trades and resolves any
        observation whose 20-bar window has elapsed.

        For each resolved blocked trade:
          - SL is checked against the WORST intra-bar price across all 20 bars
            (lowest low for bull, highest high for bear) — not just bar-20 close.
            A trade that touched SL at bar 5 and recovered by bar 20 correctly
            scores label=0 (block was right), preventing false positive feedback.
          - If no SL touch AND final close moved > min_profit → label=1 (wrong block)
          - Otherwise → label=0 (block was correct)
        The label is fed back to the entry learner via update() so it learns
        from the outcomes of signals it suppressed.
        """
        if not self._blocked_trades:
            return

        now_ts = df_1m.index[-1]
        resolved = []

        for obs in list(self._blocked_trades):
            bars_elapsed = obs.get("bars_elapsed", 0) + 1
            obs["bars_elapsed"] = bars_elapsed

            if bars_elapsed < 20:
                continue

            # 20 bars have passed — evaluate outcome
            entry_price   = obs["entry_price"]
            direction     = obs["direction"]
            sl            = obs["sl"]
            feats         = obs["feats"]
            current_price = float(df_1m["close"].iloc[-1])
            min_profit    = 0.001  # matches OnlineTradeLearner.update() default

            # ── INTRA-PERIOD SL CHECK ────────────────────────────────────────
            # Scan the actual last 20 bars for the worst adverse price reached.
            # Checking only the bar-20 close misses SL touches at bars 1-19 —
            # a trade stopped out at bar 5 and recovered looks profitable at bar
            # 20, producing a false label=1 that corrupts learner weights.
            window = df_1m.iloc[-20:]
            if sl and len(window) > 0:
                if direction == "bullish":
                    worst_adverse = float(window["low"].min())
                    sl_hit = worst_adverse <= sl
                else:
                    worst_adverse = float(window["high"].max())
                    sl_hit = worst_adverse >= sl
            else:
                sl_hit = False
                worst_adverse = current_price

            if direction == "bullish":
                profit_pct = (current_price - entry_price) / entry_price
            else:
                profit_pct = (entry_price - current_price) / entry_price

            if sl_hit:
                label   = 0   # SL touched intra-period — block was correct
                outcome = (
                    f"SL touched intra-period "
                    f"(worst={'low' if direction == 'bullish' else 'high'} "
                    f"{worst_adverse:.5f} vs SL {sl:.5f})"
                )
            elif profit_pct > min_profit:
                label   = 1   # Clean move in predicted direction — block was wrong
                outcome = f"profit {profit_pct:.3%} (block was wrong)"
            else:
                label   = 0   # No meaningful move — block was correct
                outcome = f"no meaningful move ({profit_pct:.3%})"

            # Feed back to entry learner
            atr_now = float(df_1m["ATR"].iloc[-2]) if "ATR" in df_1m.columns else 1.0
            mae_val = abs(entry_price - worst_adverse) / max(atr_now, 1e-9)
            self.learner.update(
                feature_dict      = feats,
                trade_profit      = profit_pct if label == 1 else -abs(profit_pct),
                mae               = mae_val,
                time_held_minutes = 20.0,
            )

            resolved.append(obs)
            await notify_admin(
                f"📚 [{symbol}] Blocked Trade Resolved\n"
                f"{'📈' if direction == 'bullish' else '📉'} Direction : {direction.upper()}\n"
                f"💰 Entry    : {entry_price:.5f} → Now: {current_price:.5f}\n"
                f"🏷️  Label    : {'✅ Wrong block (1)' if label == 1 else '✔️ Correct block (0)'}\n"
                f"📊 Outcome  : {outcome}\n"
                f"🔄 Learner trades seen: {self.learner.trades_seen}"
            )

        for obs in resolved:
            try:
                self._blocked_trades.remove(obs)
            except ValueError:
                pass

    async def record_trade_result(self, trade_id, exit_price, symbol, mfe=None, mae=None, time_held=None):
        async with self._lock:
            entry = self._open_trades.pop(trade_id, None)
            if not entry:
                return

            entry_price = entry["entry_price"]
            trade_dir   = entry.get("direction", "bullish")
            if trade_dir == "bearish":
                profit_pct = (entry_price - exit_price) / entry_price
            else:
                profit_pct = (exit_price - entry_price) / entry_price

            # --- SYMMETRICAL REWARD LOGIC (unchanged) ---
            if profit_pct > 0:
                if mfe is not None and mae is not None and mae > 0:
                    raw    = profit_pct / (mae + 1e-6)
                    reward = np.tanh(raw * 2.0)
                else:
                    reward = np.tanh(profit_pct * 10.0)
            else:
                reward = np.tanh(profit_pct * 100.0)

            reward      = float(np.clip(reward, -1.0, 1.0))
            label       = 1 if profit_pct > 0 else 0
            signal_type = entry.get("signal_type")

            # ── GUARDIAN WIN RATE FEEDBACK ────────────────────────────────────
            # When a trade originated from an ASA Phase 1 signal, feed the real
            # P&L outcome back into the Guardian win rate tracker so it can
            # suspend itself independently of the 200-step revalidation cycle.
            # Phase 1 signal_type tags: "ASA [ET+GNB+SVM-confluence] conf=..."
            # ET+GNB+SVM+LR-confluence is the only valid Phase 1 tag — all four models required.
            _phase1_tags = ("ET+GNB+SVM+LR-confluence",)
            if signal_type and any(tag in str(signal_type) for tag in _phase1_tags):
                trade_dir = entry.get("direction", "bullish")
                self.asa.record_guardian_outcome(trade_dir, profit_pct)

            # ── STUDENT WIN RATE FEEDBACK ─────────────────────────────────────
            # Feed real P&L outcomes back into each student phase's win rate tracker
            # so they can independently suspend themselves if their live performance
            # deteriorates, exactly like the Guardian does for Phase 1 signals.
            _phase2_tags = ("Guardian+ET+PAC+SVM+LR", "ET+GNB+SVM+LR-P2fallback")
            _phase3_tags = ("PAC+SGD+ET+SVM+LR", "Guardian+ET+PAC+SVM+LR-P3fallback",
                            "ET+GNB+SVM+LR-P3fallback")
            if signal_type and any(tag in str(signal_type) for tag in _phase2_tags):
                trade_dir = entry.get("direction", "bullish")
                self.asa.record_student_outcome(phase=2, direction=trade_dir, profit_pct=profit_pct)
            elif signal_type and any(tag in str(signal_type) for tag in _phase3_tags):
                trade_dir = entry.get("direction", "bullish")
                self.asa.record_student_outcome(phase=3, direction=trade_dir, profit_pct=profit_pct)

            # ── HMM REGIME OUTCOME FEEDBACK ───────────────────────────────────
            # Feed the real trade outcome back into the regime tracker so the
            # ASA learns which HMM regimes are profitable over live trades.
            # regime_at_entry was snapshotted when the signal fired — reflects
            # the actual market state the model was trading in.
            _is_asa_trade_regime = signal_type is not None and "ASA" in str(signal_type)
            if _is_asa_trade_regime:
                _regime_at_entry = entry.get("hmm_regime_at_entry", "unknown")
                self.asa.record_regime_outcome(_regime_at_entry, profit_pct)

            # ── 10-TRADE ASA REVALIDATION TRIGGER ───────────────────────────
            # Every 10 closed ASA trades, force an immediate _revalidate pass
            # regardless of the 200-step candle counter. This ensures the ASA
            # re-checks its own accuracy against real closed trade outcomes rather
            # than waiting up to 200 new candles before self-correcting.
            # Uses the stored _retrain_df_1m/_retrain_df_5m snapshots so no
            # df argument is needed here. Skipped if:
            #   • ASA is not model_ready (no trained model to evaluate)
            #   • a batch retrain is in progress (data is being replaced)
            #   • _retrain_df_1m is not yet available (first startup)
            _is_asa_trade = signal_type is not None and "ASA" in str(signal_type)
            if _is_asa_trade and self.asa.model_ready:
                self.asa._asa_closed_trade_count = getattr(self.asa, "_asa_closed_trade_count", 0) + 1
                if (self.asa._asa_closed_trade_count % 10 == 0
                        and not getattr(self.asa, "_training_in_progress", False)
                        and getattr(self.asa, "_retrain_df_1m", None) is not None
                        and getattr(self.asa, "_retrain_df_5m", None) is not None):
                    _df1_rv = self.asa._retrain_df_1m.copy()
                    _df5_rv = self.asa._retrain_df_5m.copy()
                    print(
                        f"[ASA] {symbol}: 10-trade revalidation triggered "
                        f"(total ASA trades={self.asa._asa_closed_trade_count})"
                    )
                    try:
                        loop = asyncio.get_running_loop()
                        loop.run_in_executor(None, self.asa._revalidate, _df1_rv, _df5_rv)
                    except RuntimeError:
                        self.asa._revalidate(_df1_rv, _df5_rv)

            # ── QUALITY CLASSIFIER SHADOW COUNTER (per-direction) ────────────
            # Increment the direction-specific counter on every closed trade.
            # Gate only activates when BOTH bull AND bear have reached the minimum
            # shadow threshold — prevents one-directional markets from activating
            # blocking rights for the untested direction.
            _trade_dir_for_shadow = entry.get("direction", "bullish")
            _has_qclf_bull = getattr(self.asa, "_quality_clf_bull", None) is not None
            _has_qclf_bear = getattr(self.asa, "_quality_clf_bear", None) is not None
            _qgate_active  = getattr(self.asa, "_quality_gate_active", False)
            if (_has_qclf_bull or _has_qclf_bear) and not _qgate_active:
                _min_shadow = AutonomousStrategyAgent.QUALITY_MIN_SHADOW
                if _trade_dir_for_shadow == "bullish" and _has_qclf_bull:
                    self.asa._quality_shadow_bull = getattr(self.asa, "_quality_shadow_bull", 0) + 1
                elif _trade_dir_for_shadow == "bearish" and _has_qclf_bear:
                    self.asa._quality_shadow_bear = getattr(self.asa, "_quality_shadow_bear", 0) + 1
                _n_bull_shadow = getattr(self.asa, "_quality_shadow_bull", 0)
                _n_bear_shadow = getattr(self.asa, "_quality_shadow_bear", 0)
                # Both directions must independently satisfy the shadow minimum.
                # If one classifier is missing (failed accuracy gate), only
                # the present one needs to satisfy the threshold.
                _bull_ok = (not _has_qclf_bull) or (_n_bull_shadow >= _min_shadow)
                _bear_ok = (not _has_qclf_bear) or (_n_bear_shadow >= _min_shadow)
                if _bull_ok and _bear_ok:
                    self.asa._quality_gate_active = True
                    if not getattr(self.asa, "_quality_gate_notified", False):
                        self.asa._quality_gate_notified = True
                        await notify_admin(
                            f"[ASA] {symbol}: Quality classifiers ACTIVE\n"
                            f"Bull shadow={_n_bull_shadow} acc={self.asa._quality_acc_bull:.3f} thr={self.asa._quality_thr_bull:.2f} | "
                            f"Bear shadow={_n_bear_shadow} acc={self.asa._quality_acc_bear:.3f} thr={self.asa._quality_thr_bear:.2f}"
                        )

            # ── QUALITY TRADE BUFFER ─────────────────────────────────────────
            # When a real ASA trade closes, store its feature vector and actual
            # reward so the next full batch retrain can incorporate live outcomes.
            # Only ASA signals are stored — rule-based sweep/MSS entries don't
            # carry ASA feature vectors and would pollute the quality training set.
            # Reward uses same formula as quality classifier training:
            #   reward = MFE/ATR - QUALITY_ALPHA × MAE/ATR
            _is_asa_signal = signal_type is not None and "ASA" in str(signal_type)
            if _is_asa_signal and mfe is not None and mae is not None:
                _atr_entry = entry.get("atr_at_entry", None)
                if _atr_entry and float(_atr_entry) > 1e-9:
                    _atr_entry = float(_atr_entry)
                    # mfe and mae are price-pct (e.g. 0.023 = 2.3% of entry price).
                    # Convert to ATR units: (pct × entry_price) / ATR
                    _entry_p   = float(entry.get("entry_price", 1.0))
                    _alpha_q   = AutonomousStrategyAgent.QUALITY_ALPHA
                    _live_mfe  = max((float(mfe) * _entry_p) / _atr_entry, 0.0)
                    _live_mae  = max((float(mae) * _entry_p) / _atr_entry, 0.0)
                    _live_reward = float(_live_mfe - (_alpha_q * _live_mae))
                    # Use "asa_features" (37-dim ASA vector) NOT self.feature_names
                    # (12 rule-based features). Quality classifier trains on ASA
                    # FEATURE_NAMES — reading rule-based keys produces all zeros.
                    _asa_fvec = entry.get("asa_features", None)
                    if _asa_fvec is not None and len(_asa_fvec) == len(AutonomousStrategyAgent.FEATURE_NAMES):
                        _buf = getattr(self.asa, "_quality_trade_buffer", None)
                        if _buf is not None:
                            _buf.append({
                                "x":      _asa_fvec,
                                "dir":    trade_dir,
                                "reward": _live_reward,
                            })

            # --- Build & store record (unchanged) ---
            record = {
                **entry,
                "features":     [entry.get(f, 0.0) for f in self.feature_names],
                "exit_price":   exit_price,
                "profit_label": label,
                "reward":       reward,
                "mfe":          mfe,
                "mae":          mae,
                "time_held":    time_held,
            }
            self.signal_history.append(record)

            if mae is not None and signal_type:
                if signal_type not in self.recent_mae_by_signal:
                    self.recent_mae_by_signal[signal_type] = []
                self.recent_mae_by_signal[signal_type].append(mae)

            # Track class distribution (unchanged)
            self.class_counts[label] = self.class_counts.get(label, 0) + 1
            self.pos_seen = self.class_counts.get(1, 0)
            self.neg_seen = self.class_counts.get(0, 0)

            history_snapshot = list(self.signal_history)

  
            # ----------------------------------------------------------------
            mae_val      = mae if mae is not None else 0.0  # always >= 0, never negative
            feature_dict = {f: entry.get(f, 0.0) for f in self.feature_names}
            time_held_mins = (time_held / 60.0) if time_held is not None else 0.0

            # Only update learner weights when not frozen — prevent learning
            # from trades taken during a degraded regime.
            # NOTE: freezing the learner does NOT block win rate recovery.
            # Win rate is calculated from signal_history (raw trade outcomes)
            # which continues to be updated below regardless of freeze state.
            # The recovery check in the degradation guard reads signal_history
            # directly, so the bot will unfreeze itself as soon as enough
            # winning trades accumulate — no deadlock possible.
            if not self.learning_frozen:
                self.learner.update(
                    feature_dict = feature_dict,
                    trade_profit = profit_pct,  # +ve = win, -ve = loss
                    mae          = mae_val,     # always positive, never negate
                    time_held_minutes = time_held_mins,
                )
            # Flips True once WelfordNormalizer has seen 10+ live trades
            self.model_ready = self.learner.normalizer.is_ready
            
   
    
    # Notify admin ONCE when the transition happens
            if self.model_ready and not self._learner_ready_notified:
                await notify_admin(f"🚀 Model Fully Trained: {symbol} is now using ML filtering.")
                self._learner_ready_notified = True            

            # ----------------------------------------------------------------
            # DEGRADATION GUARD
            # When win rate collapses:
            #   - Freeze learner weight updates (stop learning from bad conditions)
            #   - Suspend ASA (fully ML-driven, unreliable when degraded)
            #   - Rule-based signals remain active (ML gate bypassed when frozen)
            # When win rate recovers:
            #   - Unfreeze learner so it resumes updating
            #   - ASA revalidation handles its own unsuspend independently
            #   - Notify admin of recovery
            # ----------------------------------------------------------------
            recent = history_snapshot[-self.degradation_window:]
            if len(recent) >= self.min_degradation_samples:
                wins     = sum(1 for r in recent if r["profit_label"] == 1)
                win_rate = wins / len(recent)
                if win_rate < self.min_acceptable_win_rate:
                    if not self.learning_frozen:
                        self.learning_frozen = True
                        self.asa._suspended  = True
                        self.asa._suspended_by_degradation = True
                        await notify_admin(
                            f"⚠️ [{symbol}] DEGRADATION: win rate={win_rate:.0%} below floor={self.min_acceptable_win_rate:.0%}.\n"
                            f"Learner updates frozen. ASA suspended. Rule-based signals still active."
                        )
                        self._schedule_state_save(symbol)
                elif self.learning_frozen and win_rate > self.min_acceptable_win_rate + 0.05:
                    self.learning_frozen = False
                    self.asa._suspended_by_degradation = False
                    # ASA unsuspend is intentionally left to its own revalidation cycle
                    await notify_admin(
                        f"✅ [{symbol}] RECOVERY: win rate={win_rate:.0%} recovered above {self.min_acceptable_win_rate + 0.05:.0%}.\n"
                        f"Learner updates resumed. ML filter re-engaged. ASA will resume after next revalidation."
                    )
                    self._schedule_state_save(symbol)

            # ----------------------------------------------------------------
            # PERSIST — save learner to MongoDB every 5 trades per symbol.
            # Avoids hammering the DB on every close while losing at most
            # 4 trades of learning on a crash (acceptable tradeoff).
            # ----------------------------------------------------------------
            if self.learner.trades_seen % 5 == 0:
                await self._save_learner(symbol)
                await self._save_exit_learner(symbol)
                await self._save_strategy_state(symbol)

    # ----------------------------------------------------------------
    # SAVE — persists the learner for this symbol to MongoDB.
    # One document per symbol, always upserted (overwritten in place).
    # Called every 5 trades from record_trade_result above.
    # ----------------------------------------------------------------
    async def _save_learner(self, symbol: str):
        try:
            # 1. Serialize learner state directly to a dictionary in memory
            state = {
                "entry_learner_version": OnlineTradeLearner.ENTRY_LEARNER_VERSION,
                "feature_names": self.learner.feature_names,
                "lr": self.learner.lr,
                "l2": self.learner.l2,
                "lr_cap": self.learner.lr_cap,
                "mae_scale": self.learner.mae_scale,
                "shadow_mode": self.learner.shadow_mode,
                "prior_means": self.learner.prior_means,
                "prior_stds": self.learner.prior_stds,
                "prior_weight": self.learner.prior_weight,
                "weights": self.learner.weights.tolist(),
                "bias": self.learner.bias,
                "trades_seen": self.learner.trades_seen,
                "recent_results": list(self.learner.recent_results),
                "window_size": self.learner.recent_results.maxlen,
                "normalizer": self.learner.normalizer.to_dict(),
                "drift_detector": self.learner.drift_detector.to_dict()
            }

            # 2. Convert to JSON string, then to bytes, compress, and encode to base64
            raw_bytes = json.dumps(state, cls=_JsonSafe).encode("utf-8")
            learner_b64 = base64.b64encode(gzip.compress(raw_bytes)).decode("utf-8")

            # 3. Upsert: one document per symbol, overwritten every save
            await self.db.learners.update_one(
                {"symbol": symbol},
                {"$set": {
                    "symbol":       symbol,
                    "learner_json": learner_b64,
                    "trades_seen":  self.learner.trades_seen,
                    "win_rate":     float(np.mean(self.learner.recent_results))
                                    if self.learner.recent_results else None,
                    "updated_at":   datetime.now(timezone.utc), # Replaced deprecated utcnow()
                }},
                upsert=True,
            )
            print(f"[LEARNER] ✅ Saved {symbol} | trades={self.learner.trades_seen}")

        except Exception as e:
            await notify_admin(f"[LEARNER SAVE ERROR] {symbol}: {e}")



    async def _load_learner(self, symbol: str, notify_on_version_change: bool = True) -> bool:
        try:
            doc = await self.db.learners.find_one({"symbol": symbol})

            if not doc:
                print(f"[LEARNER] ⚠️  No saved learner for {symbol} — starting fresh")
                return False

            # 1. Decode base64, decompress, and load JSON directly into memory
            raw_bytes = gzip.decompress(base64.b64decode(doc["learner_json"]))
            state = json.loads(raw_bytes.decode("utf-8"))

            # 2. Version check — mismatch means architecture changed, start fresh.
            # notify_on_version_change=False on periodic syncs — the admin was already
            # notified at startup and does not need a repeat every hour until the new
            # version is saved to DB after the first closed trade.
            saved_entry_version = state.get("entry_learner_version", None)
            curr_entry_version  = OnlineTradeLearner.ENTRY_LEARNER_VERSION
            if saved_entry_version != curr_entry_version:
                print(
                    f"[LEARNER] 🔁 {symbol}: version mismatch "
                    f"({saved_entry_version!r} → {curr_entry_version!r}) — starting fresh."
                )
                if notify_on_version_change:
                    await notify_admin(
                        f"⚙️ [Entry Learner] {symbol} — Reset\n"
                        f"Version {saved_entry_version!r} → {curr_entry_version!r}\n"
                        f"Will retrain from next closed trade."
                    )
                return False

            # 3. Reconstruct the OnlineTradeLearner object without file I/O
            self.learner = OnlineTradeLearner(
                feature_names=state["feature_names"],
                lr=state["lr"],
                l2=state["l2"],
                lr_cap=state["lr_cap"],
                mae_scale=state["mae_scale"],
                shadow_mode=state["shadow_mode"],
                prior_means=state.get("prior_means"),
                prior_stds=state.get("prior_stds"),
                prior_weight=state.get("prior_weight", 10),
                window_size=state["window_size"],
                weight_clip=state.get("weight_clip", 10.0),
            )
            
            # Restore dynamic properties
            self.learner.weights = np.array(state["weights"])
            self.learner.bias = state["bias"]
            self.learner.trades_seen = state["trades_seen"]
            self.learner.recent_results = deque(state["recent_results"], maxlen=state["window_size"])
            self.learner.normalizer = WelfordNormalizer.from_dict(state["normalizer"])
            self.learner.drift_detector = DriftDetector.from_dict(state["drift_detector"])

            # 3. Sync model_ready with the restored normalizer state
            self.model_ready = self.learner.normalizer.is_ready
            
            if self.model_ready and not self._learner_ready_notified:
                await notify_admin(f"✅ Learner Ready for {symbol} (Loaded from DB)")
                self._learner_ready_notified = True
                
            print(
                f"[LEARNER] ✅ Loaded {symbol} | "
                f"trades={self.learner.trades_seen} | "
                f"ready={self.model_ready} | "
                f"win_rate={doc.get('win_rate')}"
            )
            return True

        except Exception as e:
            await notify_admin(f"[LEARNER LOAD ERROR] {symbol}: {e}")
            return False


    # ----------------------------------------------------------------
    # EXIT LEARNER — save / load (mirrors entry learner pattern exactly)
    # ----------------------------------------------------------------

    async def _save_exit_learner(self, symbol: str):
        try:
            state = {
                "exit_learner_version": ExitOnlineLearner.EXIT_LEARNER_VERSION,
                "feature_names": self.exit_learner.feature_names,
                "lr":            self.exit_learner.lr,
                "l2":            self.exit_learner.l2,
                "lr_cap":        self.exit_learner.lr_cap,
                "mae_scale":     self.exit_learner.mae_scale,
                "shadow_mode":   self.exit_learner.shadow_mode,
                "prior_means":   self.exit_learner.prior_means,
                "prior_stds":    self.exit_learner.prior_stds,
                "prior_weight":  self.exit_learner.prior_weight,
                "weight_clip":   self.exit_learner.weight_clip,
                "weights":       self.exit_learner.weights.tolist(),
                "bias":          self.exit_learner.bias,
                "trades_seen":       self.exit_learner.trades_seen,
                "completed_trades":  self.exit_learner.completed_trades,
                "recent_results":    list(self.exit_learner.recent_results),
                "window_size":   self.exit_learner.recent_results.maxlen,
                "normalizer":    self.exit_learner.normalizer.to_dict(),
                "drift_detector":self.exit_learner.drift_detector.to_dict(),
            }
            raw_bytes    = json.dumps(state, cls=_JsonSafe).encode("utf-8")
            learner_b64  = base64.b64encode(gzip.compress(raw_bytes)).decode("utf-8")

            await self.db.exit_learners.update_one(
                {"symbol": symbol},
                {"$set": {
                    "symbol":       symbol,
                    "learner_json": learner_b64,
                    "trades_seen":  self.exit_learner.trades_seen,
                    "win_rate":     float(np.mean(self.exit_learner.recent_results))
                                    if self.exit_learner.recent_results else None,
                    "updated_at":   datetime.now(timezone.utc),
                }},
                upsert=True,
            )
            print(f"[EXIT LEARNER] ✅ Saved {symbol} | trades={self.exit_learner.trades_seen}")

        except Exception as e:
            await notify_admin(f"[EXIT LEARNER SAVE ERROR] {symbol}: {e}")

    async def _load_exit_learner(self, symbol: str, notify_on_version_change: bool = True) -> bool:
        try:
            doc = await self.db.exit_learners.find_one({"symbol": symbol})
            if not doc:
                print(f"[EXIT LEARNER] ⚠️  No saved exit learner for {symbol} — starting fresh")
                return False

            raw_bytes = gzip.decompress(base64.b64decode(doc["learner_json"]))
            state     = json.loads(raw_bytes.decode("utf-8"))

            # Version check BEFORE reconstructing — if version changed, discard
            # saved state entirely and return False so the caller does not mark
            # exit_model_ready=True or fire "[SYSTEM] Exit model synchronized".
            # notify_on_version_change=False on periodic syncs to prevent spam.
            saved_exit_version = state.get("exit_learner_version", None)
            curr_exit_version  = ExitOnlineLearner.EXIT_LEARNER_VERSION
            if saved_exit_version != curr_exit_version:
                print(
                    f"[EXIT LEARNER] 🔁 {symbol}: version changed "
                    f"({saved_exit_version!r} → {curr_exit_version!r}) — discarding saved weights."
                )
                self.exit_learner     = ExitOnlineLearner()  # fresh instance
                self.exit_model_ready = False
                if notify_on_version_change:
                    await notify_admin(
                        f"⚙️ [Exit Learner] {symbol} — Reset\n"
                        f"Version {saved_exit_version!r} → {curr_exit_version!r}\n"
                        f"Will retrain from next closed trade."
                    )
                return False  # not loaded — caller must not mark exit_model_ready=True

            self.exit_learner = ExitOnlineLearner(
                feature_names=state["feature_names"],
                lr=state["lr"],
                l2=state["l2"],
                lr_cap=state["lr_cap"],
                mae_scale=state["mae_scale"],
                shadow_mode=state["shadow_mode"],
                prior_means=state.get("prior_means"),
                prior_stds=state.get("prior_stds"),
                prior_weight=state.get("prior_weight", 10),
                window_size=state["window_size"],
                weight_clip=state.get("weight_clip", 10.0),
            )
            self.exit_learner.weights        = np.array(state["weights"])
            self.exit_learner.bias           = state["bias"]
            self.exit_learner.trades_seen      = state["trades_seen"]
            self.exit_learner.completed_trades = state.get("completed_trades", 0)
            self.exit_learner.recent_results   = deque(state["recent_results"], maxlen=state["window_size"])
            self.exit_learner.normalizer     = WelfordNormalizer.from_dict(state["normalizer"])
            self.exit_learner.drift_detector = DriftDetector.from_dict(state["drift_detector"])

            self.exit_model_ready = self.exit_learner.normalizer.is_ready

            if self.exit_model_ready and not self._exit_learner_ready_notified:
                await notify_admin(f"✅ Exit Learner Ready for {symbol} (Loaded from DB)")
                self._exit_learner_ready_notified = True

            print(
                f"[EXIT LEARNER] ✅ Loaded {symbol} | "
                f"trades={self.exit_learner.trades_seen} | "
                f"ready={self.exit_model_ready} | "
                f"win_rate={doc.get('win_rate')}"
            )
            return True

        except Exception as e:
            await notify_admin(f"[EXIT LEARNER LOAD ERROR] {symbol}: {e}")
            return False

    # ----------------------------------------------------------------
    # ASA — save / load (mirrors entry/exit learner pattern)
    # Persists the SGDClassifier, normalizer, and MAE pools to MongoDB.
    # Collection: asa_learners  |  Key: symbol
    # ----------------------------------------------------------------

    async def _save_asa(self, symbol: str):
        # ── Serialisation is CPU-bound (joblib + gzip + base64 on large ML models).
        # Running it synchronously inside async def blocks the event loop for
        # hundreds of milliseconds — long enough to drop MetaApi websocket
        # heartbeats and stall tick processing for all other symbols.
        # Solution: snapshot all inference-critical attributes under _model_lock
        # on the event loop (fast — microseconds), then push ALL heavy serialisation
        # work into a thread via run_in_executor. The snapshot is a dict of object
        # references captured while the lock prevents a concurrent atomic swap, so
        # the executor thread always serialises a consistent, fully-swapped state.
        def _joblib_to_bytes(obj):
            buf = io.BytesIO()
            joblib.dump(obj, buf)
            return buf.getvalue()

        # ── SNAPSHOT under _model_lock (event loop) ──────────────────────────
        # All inference-critical attributes are read here while _batch_train_inner
        # cannot be mid-swap. The heavy joblib/gzip work happens in the executor
        # with a stable snapshot, not with live self.* reads that could race.
        asa = self.asa
        with asa._model_lock:
            snap_clf              = asa.clf
            snap_batch_clf        = getattr(asa, "_batch_clf", None)
            snap_extra_trees      = getattr(asa, "_extra_trees", None)
            snap_svm              = getattr(asa, "_svm",          None)
            snap_lr               = getattr(asa, "_lr",           None)
            snap_batch_normalizer = getattr(asa, "_batch_normalizer", None)
            snap_pac              = asa.pac
            snap_hmm              = getattr(asa, "_hmm", None)
            snap_hmm_regime_map   = dict(getattr(asa, "_hmm_regime_map", {}))
            snap_hmm_scaler       = getattr(asa, "_hmm_scaler", None)
            snap_quality_clf_bull  = getattr(asa, "_quality_clf_bull", None)
            snap_quality_clf_bear  = getattr(asa, "_quality_clf_bear", None)
            snap_quality_trade_buf = list(getattr(asa, "_quality_trade_buffer", []))

        def _serialize_asa(asa):
            """Pure synchronous serialisation — safe to run in executor thread.
            Uses pre-snapshotted model objects (captured under _model_lock above)
            so this thread never races with a concurrent atomic model swap."""
            state = {
                "symbol":                symbol,
                "shadow_mode":           asa.shadow_mode,
                "model_ready":           asa.model_ready,
                "asa_version":           AutonomousStrategyAgent.ASA_VERSION,
                "mae_bull":              list(asa._mae_bull),
                "mae_bear":              list(asa._mae_bear),
                "normalizer":            asa.normalizer.to_dict(),
                "confidence_threshold":  asa._confidence_threshold,
                "live_update_count":     asa._live_update_count,
                "suspended":             asa._suspended,
                "suspended_by_degradation": asa._suspended_by_degradation,
                "force_retrain":         asa.force_retrain,
                "train_atr_median":       getattr(asa, "_train_atr_median", None),
                "label_min_mfe":         getattr(asa, "_tuned_mfe",  AutonomousStrategyAgent.LABEL_MIN_MFE),
                "label_max_mae":         getattr(asa, "_tuned_mae",  AutonomousStrategyAgent.LABEL_MAX_MAE),
                "label_max_bars":        getattr(asa, "_tuned_bars", AutonomousStrategyAgent.LABEL_MAX_BARS),
                "clf_b64":               base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_clf))
                                         ).decode("utf-8") if asa.model_ready else None,
                "batch_clf_b64":         base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_batch_clf))
                                         ).decode("utf-8") if (asa.model_ready and snap_batch_clf is not None) else None,
                "extra_trees_b64":       base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_extra_trees))
                                         ).decode("utf-8") if (asa.model_ready and snap_extra_trees is not None) else None,
                "svm_b64":               base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_svm))
                                         ).decode("utf-8") if (asa.model_ready and snap_svm is not None) else None,
                "lr_b64":                base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_lr))
                                         ).decode("utf-8") if (asa.model_ready and snap_lr is not None) else None,
                "batch_normalizer":      snap_batch_normalizer.to_dict() if snap_batch_normalizer is not None else None,
                "pac_b64":               base64.b64encode(
                                             gzip.compress(_joblib_to_bytes(snap_pac))
                                         ).decode("utf-8") if asa.model_ready else None,
                "pac_ready":             getattr(asa, "_pac_ready", False),
                "live_updates_since_batch": getattr(asa, "_live_updates_since_batch", 0),
                "train_steps_since_revalidation": getattr(asa, "_train_steps_since_revalidation", 0),
                "partial_fit_call_counter":       getattr(asa, "_partial_fit_call_counter", 0),
                "failed_retry_count":    getattr(asa, "_failed_retry_count", 0),
                "failed_train_bar_count": getattr(asa, "_failed_train_bar_count", 0),
                "last_batch_retrain_time": getattr(asa, "_last_batch_retrain_time", 0.0),
                "clf_sample_weights":    getattr(asa, "_clf_sample_weights", {-1: 1.0, 1: 1.0}),
                "pac_sample_weights":    getattr(asa, "_pac_sample_weights", {-1: 1.0, 1: 1.0}),
                "hmm_degraded":          getattr(asa, "_hmm_degraded", False),
                "guardian_win_rate_suspended": getattr(asa, "_guardian_win_rate_suspended", False),
                "guardian_trade_log":          list(getattr(asa, "_guardian_trade_log", [])),
                "guardian_shadow_probes":      list(getattr(asa, "_guardian_shadow_probes", [])),
                "hmm_b64":        base64.b64encode(
                                      gzip.compress(_joblib_to_bytes(snap_hmm))
                                  ).decode("utf-8") if (asa.model_ready and snap_hmm is not None) else None,
                "hmm_regime_map": {str(k): v for k, v in snap_hmm_regime_map.items()}
                                  if snap_hmm is not None else {},
                "hmm_scaler_b64": base64.b64encode(
                                      gzip.compress(_joblib_to_bytes(snap_hmm_scaler))
                                  ).decode("utf-8") if (asa.model_ready and snap_hmm_scaler is not None) else None,
                "quality_clf_bull_b64": base64.b64encode(
                                            gzip.compress(_joblib_to_bytes(snap_quality_clf_bull))
                                        ).decode("utf-8") if snap_quality_clf_bull is not None else None,
                "quality_clf_bear_b64": base64.b64encode(
                                            gzip.compress(_joblib_to_bytes(snap_quality_clf_bear))
                                        ).decode("utf-8") if snap_quality_clf_bear is not None else None,
                "quality_thr_bull":     getattr(asa, "_quality_thr_bull",     0.60),
                "quality_thr_bear":     getattr(asa, "_quality_thr_bear",     0.60),
                "quality_acc_bull":     getattr(asa, "_quality_acc_bull",     0.0),
                "quality_acc_bear":     getattr(asa, "_quality_acc_bear",     0.0),
                "quality_shadow_bull":  getattr(asa, "_quality_shadow_bull",  0),
                "quality_shadow_bear":  getattr(asa, "_quality_shadow_bear",  0),
                "quality_gate_active":  getattr(asa, "_quality_gate_active",  False),
                "quality_gate_notified": getattr(asa, "_quality_gate_notified", False),
                "quality_trade_buffer":  snap_quality_trade_buf,
                # ── Student win rate state ────────────────────────────────────
                "student_trade_log_p2":    list(getattr(asa, "_student_trade_log_p2", [])),
                "student_trade_log_p3":    list(getattr(asa, "_student_trade_log_p3", [])),
                "student_p2_suspended":    getattr(asa, "_student_p2_suspended",    False),
                "student_p3_suspended":    getattr(asa, "_student_p3_suspended",    False),
                "student_p2_trade_count":  getattr(asa, "_student_p2_trade_count",  0),
                "student_p3_trade_count":  getattr(asa, "_student_p3_trade_count",  0),
                "hourly_fail_count":       getattr(asa, "_hourly_fail_count",       0),
                "hourly_suspended":        getattr(asa, "_hourly_suspended",        False),
                "hourly_suspend_until":    getattr(asa, "_hourly_suspend_until",    0.0),
                "hourly_silent_since":     getattr(asa, "_hourly_silent_since",     0.0),
                "hourly_alert_sent":       getattr(asa, "_hourly_alert_sent",       False),
                # ── Student prediction accuracy logs ─────────────────────────
                # Persisted so PAC/SGD don't lose their accuracy history on restart
                # and must not re-accumulate 50 predictions from scratch each time.
                "pac_pred_log":            list(getattr(asa, "_pac_pred_log", [])),
                "sgd_pred_log":            list(getattr(asa, "_sgd_pred_log", [])),
                # ── HMM regime outcome log ────────────────────────────────────
                # Persisted so the regime gate doesn't reset on every restart.
                # Without this the bot must re-accumulate 30 trades per regime
                # from scratch after each restart before the gate activates.
                "regime_outcome_log":      list(getattr(asa, "_regime_outcome_log", [])),
            }
            raw_bytes = json.dumps(state, cls=_JsonSafe).encode("utf-8")
            return base64.b64encode(gzip.compress(raw_bytes)).decode("utf-8")

        try:
            loop    = asyncio.get_running_loop()
            asa_b64 = await loop.run_in_executor(None, _serialize_asa, self.asa)

            await self.db.asa_learners.update_one(
                {"symbol": symbol},
                {"$set": {
                    "symbol":     symbol,
                    "asa_json":   asa_b64,
                    "updated_at": datetime.now(timezone.utc),
                }},
                upsert=True,
            )
            print(f"[ASA] ✅ Saved {symbol}")

        except Exception as e:
            await notify_admin(f"[ASA SAVE ERROR] {symbol}: {e}")

    async def _load_asa(self, symbol: str) -> bool:
        try:
            doc = await self.db.asa_learners.find_one({"symbol": symbol})
            if not doc:
                print(f"[ASA] ⚠️  No saved ASA for {symbol} — starting fresh")
                return False

            raw_bytes = gzip.decompress(base64.b64decode(doc["asa_json"]))
            state     = json.loads(raw_bytes.decode("utf-8"))

            self.asa.shadow_mode           = state["shadow_mode"]
            self.asa.model_ready           = state["model_ready"]
            self.asa._mae_bull             = deque(state["mae_bull"], maxlen=500)
            self.asa._mae_bear             = deque(state["mae_bear"], maxlen=500)
            self.asa.normalizer            = WelfordNormalizer.from_dict(state["normalizer"])
            self.asa._confidence_threshold = float(state.get("confidence_threshold", 0.60))
            self.asa._live_update_count    = int(state.get("live_update_count", 0))
            self.asa._suspended            = bool(state.get("suspended", False))
            self.asa._suspended_by_degradation = bool(state.get("suspended_by_degradation", False))
            self.asa.force_retrain         = bool(state.get("force_retrain", False))

            if self.asa.force_retrain:
                await notify_admin(f"[ASA] 🔁 {symbol}: force_retrain flag detected — will retrain on next candle.")

            # ── AUTO-DETECT VERSION AND LABEL PARAM CHANGES ──────────────────
            # Compare the version and params used to train the saved model against
            # current code. Any mismatch sets model_ready=False and triggers
            # an automatic retrain on the next candle.
            saved_version  = state.get("asa_version", None)
            curr_version   = AutonomousStrategyAgent.ASA_VERSION
            version_changed = saved_version != curr_version

            if version_changed:
                print(
                    f"[ASA] 🔁 {symbol}: version changed "
                    f"({saved_version!r} → {curr_version!r}) — triggering retrain."
                )
            # Label params: the auto-tuner picks the best MFE/MAE/BARS per symbol
            # and saves them as _tuned_mfe / _tuned_mae / _tuned_bars.
            # These intentionally differ from the class-level defaults — comparing
            # saved tuned params against class defaults always triggers a spurious
            # retrain. Only retrain when VERSION changes (real architecture change).
            params_changed = version_changed

            change_reasons = []
            if version_changed:
                change_reasons.append(f"version {saved_version!r} → {curr_version!r}")

            if params_changed:
                self.asa.model_ready   = False
                self.asa.force_retrain = True
                if change_reasons:
                    print(
                        f"[ASA] ⚙️  {symbol}: retrain triggered — "
                        + ", ".join(change_reasons)
                    )

            if params_changed:
                # ── VERSION CHANGED: do NOT restore old weights ──────────────
                # The old clf/batch_clf/pac were trained on a different feature
                # set or architecture.  Loading them would mean get_signal() uses
                # stale weights in the window between startup and the background
                # retrain completing, producing garbage signals.
                # Reset all live-update counters so Phase logic and the normalizer
                # restart from zero during _batch_train_inner.
                self.asa._pac_ready                      = False
                self.asa._live_updates_since_batch       = 0
                self.asa._live_update_count              = 0
                self.asa._train_steps_since_revalidation = 0
                self.asa._partial_fit_call_counter       = 0
                self.asa._failed_retry_count             = 0
                self.asa._failed_train_bar_count         = 0
                self.asa._asa_closed_trade_count         = 0
                # Clear quality trade buffer — vectors built with old FEATURE_NAMES
                # layout would feed misaligned features into the new quality classifier.
                # Reset shadow counters and gate so quality clf re-earns its rights
                # under the new feature set from scratch.
                from collections import deque as _deque
                self.asa._quality_trade_buffer           = _deque(maxlen=500)
                self.asa._quality_shadow_bull            = 0
                self.asa._quality_shadow_bear            = 0
                self.asa._quality_gate_active            = False
                self.asa._quality_gate_notified          = False
                # Reset escalation state — clean slate on version change.
                self.asa._hourly_fail_count    = 0
                self.asa._hourly_suspended     = False
                self.asa._hourly_suspend_until = 0.0
                self.asa._hourly_silent_since  = 0.0
                self.asa._hourly_alert_sent    = False
                # Reset student win rate state — old trade logs are from a different
                # model architecture and are not valid evidence for the new version.
                self.asa._student_trade_log_p2   = deque(maxlen=200)
                self.asa._student_trade_log_p3   = deque(maxlen=200)
                self.asa._student_p2_suspended   = False
                self.asa._student_p3_suspended   = False
                self.asa._student_p2_trade_count = 0
                self.asa._student_p3_trade_count = 0
                # Reset regime outcome log — old entries were recorded with a broken
                # HMM decoder (1m bars through 5m scaler) so all trades were tagged
                # volatile. That history is invalid under the corrected decoder.
                self.asa._regime_outcome_log = deque(maxlen=500)
                # Reset Guardian trade log — old win/loss records belong to a different
                # model architecture. Carrying them forward means the new model inherits
                # a suspension or a false win rate from the previous version's trades.
                # Must start from zero evidence so the new version earns its own record.
                self.asa._guardian_trade_log          = deque(maxlen=200)
                self.asa._guardian_win_rate_suspended = False
                self.asa._guardian_shadow_probes      = deque(maxlen=500)
                print(f"[ASA] {symbol}: old weights NOT loaded — version changed, starting clean.")
            else:
                # ── SAME VERSION: restore weights and all counters normally ──
                def _joblib_from_bytes(data):
                    return joblib.load(io.BytesIO(data))

                if state.get("clf_b64"):
                    self.asa.clf = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["clf_b64"]))
                    )
                if state.get("batch_clf_b64"):
                    self.asa._batch_clf = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["batch_clf_b64"]))
                    )
                if state.get("extra_trees_b64"):
                    self.asa._extra_trees = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["extra_trees_b64"]))
                    )
                if state.get("svm_b64"):
                    self.asa._svm = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["svm_b64"]))
                    )
                if state.get("lr_b64"):
                    self.asa._lr = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["lr_b64"]))
                    )
                if state.get("batch_normalizer"):
                    self.asa._batch_normalizer = WelfordNormalizer.from_dict(state["batch_normalizer"])
                if state.get("pac_b64"):
                    self.asa.pac = _joblib_from_bytes(
                        gzip.decompress(base64.b64decode(state["pac_b64"]))
                    )
                self.asa._pac_ready                      = bool(state.get("pac_ready", False))
                self.asa._live_updates_since_batch       = int(state.get("live_updates_since_batch", 0))
                self.asa._train_steps_since_revalidation = int(state.get("train_steps_since_revalidation", 0))
                self.asa._partial_fit_call_counter       = int(state.get("partial_fit_call_counter", 0))
                self.asa._failed_retry_count             = int(state.get("failed_retry_count", 0))
                self.asa._failed_train_bar_count         = int(state.get("failed_train_bar_count", 0))
                # Restore the daily retrain clock — default to now so the bot waits
                # a full 2h after a fresh deploy before triggering the first retrain.
                # If the saved timestamp exists, the real elapsed time is respected.
                self.asa._last_batch_retrain_time = float(state.get("last_batch_retrain_time", tm.time()))
                # Restore class-balance weights — prevents equal-weight partial_fit
                # after restart when training data was imbalanced bull/bear.
                saved_clf_sw = state.get("clf_sample_weights", None)
                if saved_clf_sw and isinstance(saved_clf_sw, dict):
                    self.asa._clf_sample_weights = {int(k): float(v) for k, v in saved_clf_sw.items()}
                    self.asa._pac_sample_weights = {int(k): float(v) for k, v in state.get("pac_sample_weights", saved_clf_sw).items()}
                # Restore HMM degradation flag — prevents degraded HMM from
                # silently resuming poisoned posterior injection after restart.
                self.asa._hmm_degraded = bool(state.get("hmm_degraded", False))
                if self.asa._hmm_degraded:
                    self.asa._hmm_posteriors = np.array([1/3, 1/3, 1/3], dtype=float)
                    print(f"[ASA] {symbol}: HMM was degraded before restart — posteriors kept neutral.")

                # ── NOTIFY: Students + ET + GaussianNB restored ──────────────
                _has_sgd = state.get("clf_b64") is not None
                _has_pac = state.get("pac_b64") is not None
                _has_et  = state.get("extra_trees_b64") is not None
                _has_gnb = state.get("batch_clf_b64") is not None
                _has_svm = state.get("svm_b64") is not None
                _has_lr  = state.get("lr_b64") is not None
                _pac_rdy = bool(state.get("pac_ready", False))
                await notify_admin(
                    f"🧠 [ASA] {symbol} — Core Models Restored\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"{'✅' if _has_gnb else '⚠️'} GaussianNB (Guardian) : {'Loaded' if _has_gnb else 'Missing — will retrain'}\n"
                    f"{'✅' if _has_et  else '⚠️'} ExtraTrees            : {'Loaded' if _has_et  else 'Missing — will retrain'}\n"
                    f"{'✅' if _has_svm else '⚠️'} SVM                   : {'Loaded' if _has_svm else 'Missing — will retrain'}\n"
                    f"{'✅' if _has_lr  else '⚠️'} Logistic Regression   : {'Loaded' if _has_lr  else 'Missing — will retrain'}\n"
                    f"{'✅' if _has_sgd else '⚠️'} SGD Student           : {'Loaded' if _has_sgd else 'Missing'}\n"
                    f"{'✅' if _has_pac else '⚠️'} PAC Student           : {'Loaded' if _has_pac else 'Missing'}\n"
                    f"🔄 PAC Ready          : {_pac_rdy}\n"
                    f"📊 Live Updates       : {int(state.get('live_updates_since_batch', 0))}\n"
                    f"{'⚠️ HMM degraded before restart — posteriors neutralised.' if self.asa._hmm_degraded else ''}"
                )

            # ── RESTORE GUARDIAN WIN RATE CHECK STATE ────────────────────────
            self.asa._guardian_win_rate_suspended = bool(
                state.get("guardian_win_rate_suspended", False)
            )
            raw_log = state.get("guardian_trade_log", [])
            self.asa._guardian_trade_log = deque(
                (t for t in raw_log if isinstance(t, dict)),
                maxlen=200,
            )
            raw_probes = state.get("guardian_shadow_probes", [])
            self.asa._guardian_shadow_probes = deque(
                (p for p in raw_probes if isinstance(p, dict)),
                maxlen=100,
            )

            # ── RESTORE HMM REGIME MODEL ─────────────────────────────────────
            hmm_b64 = state.get("hmm_b64", None)
            if hmm_b64 and not params_changed:
                try:
                    self.asa._hmm = joblib.load(io.BytesIO(gzip.decompress(base64.b64decode(hmm_b64))))
                    raw_map = state.get("hmm_regime_map", {})
                    self.asa._hmm_regime_map = {int(k): v for k, v in raw_map.items()}
                    scaler_b64 = state.get("hmm_scaler_b64", None)
                    if scaler_b64:
                        self.asa._hmm_scaler = joblib.load(
                            io.BytesIO(gzip.decompress(base64.b64decode(scaler_b64)))
                        )
                    print(f"[HMM] {symbol}: restored from DB (with scaler).")
                    await notify_admin(
                        f"🌐 [ASA] {symbol} — HMM Regime Model Restored\n"
                        f"Regimes: {list(self.asa._hmm_regime_map.values())}\n"
                        f"Scaler : {'✅ Loaded' if scaler_b64 else '⚠️ Missing'}"
                    )
                except Exception as e:
                    print(f"[HMM] {symbol}: restore failed — {e}. Will retrain on next batch.")
                    await notify_admin(
                        f"⚠️ [ASA] {symbol} — HMM Restore FAILED\n"
                        f"{type(e).__name__}: {str(e)[:200]}\n"
                        f"HMM will retrain on next batch cycle."
                    )
                    self.asa._hmm = None
            else:
                self.asa._hmm = None

            if not params_changed:
                # ── RESTORE REWARD REGRESSOR ─────────────────────────────────────
                # Restore quality classifiers
                try:
                    qbull_b64 = state.get("quality_clf_bull_b64", None)
                    qbear_b64 = state.get("quality_clf_bear_b64", None)
                    self.asa._quality_clf_bull = joblib.load(
                        io.BytesIO(gzip.decompress(base64.b64decode(qbull_b64)))
                    ) if qbull_b64 else None
                    self.asa._quality_clf_bear = joblib.load(
                        io.BytesIO(gzip.decompress(base64.b64decode(qbear_b64)))
                    ) if qbear_b64 else None
                    self.asa._quality_thr_bull     = float(state.get("quality_thr_bull",     0.60))
                    self.asa._quality_thr_bear     = float(state.get("quality_thr_bear",     0.60))
                    self.asa._quality_acc_bull     = float(state.get("quality_acc_bull",     0.0))
                    self.asa._quality_acc_bear     = float(state.get("quality_acc_bear",     0.0))
                    # Restore per-direction shadow counters (backward-compatible:
                    # old saves had a single "quality_shadow_trades" key; if both
                    # per-direction keys are missing, fall back to the shared value
                    # and split it evenly so the gate doesn't reset to zero on upgrade).
                    _legacy_shadow = int(state.get("quality_shadow_trades", 0))
                    self.asa._quality_shadow_bull  = int(state.get("quality_shadow_bull", _legacy_shadow // 2))
                    self.asa._quality_shadow_bear  = int(state.get("quality_shadow_bear", _legacy_shadow // 2))
                    self.asa._quality_gate_active   = bool(state.get("quality_gate_active",  False))
                    self.asa._quality_gate_notified = bool(state.get("quality_gate_notified",False))
                    _saved_buf = state.get("quality_trade_buffer", [])
                    _buf = getattr(self.asa, "_quality_trade_buffer", None)
                    if _buf is not None and isinstance(_saved_buf, list):
                        for _e in _saved_buf[-500:]:  # cap at 500 on load
                            _buf.append(_e)
                    print(
                        f"[ASA] {symbol}: quality classifiers restored — "
                        f"bull acc={self.asa._quality_acc_bull:.3f} thr={self.asa._quality_thr_bull:.2f} shadow={self.asa._quality_shadow_bull} | "
                        f"bear acc={self.asa._quality_acc_bear:.3f} thr={self.asa._quality_thr_bear:.2f} shadow={self.asa._quality_shadow_bear} | "
                        f"gate_active={self.asa._quality_gate_active}"
                    )
                    _qbull_ok = self.asa._quality_clf_bull is not None
                    _qbear_ok = self.asa._quality_clf_bear is not None
                    await notify_admin(
                        f"🎯 [ASA] {symbol} — Quality Classifiers Restored\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"{'✅' if _qbull_ok else '⚠️'} Bull clf  : {'Loaded' if _qbull_ok else 'Missing'}\n"
                        f"   Acc={self.asa._quality_acc_bull:.1%} | Thr={self.asa._quality_thr_bull:.2f} | Shadow={self.asa._quality_shadow_bull}\n"
                        f"{'✅' if _qbear_ok else '⚠️'} Bear clf  : {'Loaded' if _qbear_ok else 'Missing'}\n"
                        f"   Acc={self.asa._quality_acc_bear:.1%} | Thr={self.asa._quality_thr_bear:.2f} | Shadow={self.asa._quality_shadow_bear}\n"
                        f"🚦 Gate Active : {self.asa._quality_gate_active}"
                    )
                except Exception as _qc_err:
                    print(f"[ASA] {symbol}: quality classifier restore failed — {_qc_err}")
                    await notify_admin(
                        f"⚠️ [ASA] {symbol} — Quality Classifiers Restore FAILED\n"
                        f"{type(_qc_err).__name__}: {str(_qc_err)[:200]}\n"
                        f"Quality gate will be inactive until next retrain."
                    )
                    self.asa._quality_clf_bull = None
                    self.asa._quality_clf_bear = None

                # ── RESTORE TUNED LABEL PARAMS (always, regardless of version) ────
                # These are the symbol-specific MFE/MAE/BARS picked by the auto-tuner
                # during _batch_train_inner.  update_live, _revalidate, and _label_bar
                # all call getattr(self, "_tuned_*", None) — if the attributes are
                # missing after a restart the fallback reverts to the class-level
                # defaults, which differ from the values the model was trained on,
                # causing a param mismatch that silently breaks retraining and
                # revalidation.  Restore them here so post-restart behaviour matches
                # the original training session exactly.
                self.asa._tuned_mfe  = float(state.get("label_min_mfe",  AutonomousStrategyAgent.LABEL_MIN_MFE))
                self.asa._tuned_mae  = float(state.get("label_max_mae",  AutonomousStrategyAgent.LABEL_MAX_MAE))
                self.asa._tuned_bars = int(state.get("label_max_bars", AutonomousStrategyAgent.LABEL_MAX_BARS))
                _saved_atr_med = state.get("train_atr_median", None)
                if _saved_atr_med is not None:
                    self.asa._train_atr_median = float(_saved_atr_med)
                print(
                    f"[ASA] {symbol}: restored tuned label params — "
                    f"MFE={self.asa._tuned_mfe} MAE={self.asa._tuned_mae} BARS={self.asa._tuned_bars}"
                )

                # ── RESTORE HOURLY RETRAIN ESCALATION STATE ──────────────────────
                self.asa._hourly_fail_count    = int(state.get("hourly_fail_count",    0))
                self.asa._hourly_suspended     = bool(state.get("hourly_suspended",    False))
                self.asa._hourly_suspend_until = float(state.get("hourly_suspend_until", 0.0))
                self.asa._hourly_silent_since  = float(state.get("hourly_silent_since",  0.0))
                self.asa._hourly_alert_sent    = bool(state.get("hourly_alert_sent",    False))
                if self.asa._hourly_suspended:
                    _hours_silent  = (tm.time() - self.asa._hourly_silent_since) / 3600.0 if self.asa._hourly_silent_since > 0 else 0.0
                    _next_retry_in = max(0.0, (self.asa._hourly_suspend_until - tm.time()) / 3600.0)
                    await notify_admin(
                        f"\U0001f534 [ASA] {symbol} \u2014 Restarted WHILE SUSPENDED\n"
                        f"\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\u2501\n"
                        f"Trading was suspended before restart.\n"
                        f"Suspended for {_hours_silent:.1f}h total.\n"
                        f"Next 4h retry in {_next_retry_in:.1f}h.\n"
                        f"Consecutive failures: {self.asa._hourly_fail_count}"
                    )
                elif self.asa._hourly_fail_count > 0:
                    await notify_admin(
                        f"\u26a0\ufe0f [ASA] {symbol} \u2014 {self.asa._hourly_fail_count} "
                        f"consecutive hourly failure(s) on record.\n"
                        f"Next failure will escalate to cold-start retrain."
                    )

                # ── RESTORE STUDENT WIN RATE STATE ───────────────────────────────
                try:
                    _raw_p2 = state.get("student_trade_log_p2", [])
                    _raw_p3 = state.get("student_trade_log_p3", [])
                    self.asa._student_trade_log_p2   = deque(
                        (t for t in _raw_p2 if isinstance(t, dict)), maxlen=200)
                    self.asa._student_trade_log_p3   = deque(
                        (t for t in _raw_p3 if isinstance(t, dict)), maxlen=200)
                    self.asa._student_p2_suspended   = bool(state.get("student_p2_suspended",  False))
                    self.asa._student_p3_suspended   = bool(state.get("student_p3_suspended",  False))
                    self.asa._student_p2_trade_count = int(state.get("student_p2_trade_count", 0))
                    self.asa._student_p3_trade_count = int(state.get("student_p3_trade_count", 0))
                    await notify_admin(
                        f"📚 [ASA] {symbol} — Student Win Rate State Restored\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"Phase 2 trades : {self.asa._student_p2_trade_count} | "
                        f"Suspended: {self.asa._student_p2_suspended}\n"
                        f"Phase 3 trades : {self.asa._student_p3_trade_count} | "
                        f"Suspended: {self.asa._student_p3_suspended}\n"
                        f"P2 unlock gate : {self.asa.STUDENT_MIN_TRADES_PHASE2} trades | "
                        f"P3 unlock gate : {self.asa.STUDENT_MIN_TRADES_PHASE3} trades"
                    )
                except Exception as _sw_err:
                    print(f"[ASA] {symbol}: student win rate restore failed — {_sw_err}")
                    self.asa._student_trade_log_p2   = deque(maxlen=200)
                    self.asa._student_trade_log_p3   = deque(maxlen=200)
                    self.asa._student_p2_suspended   = False
                    self.asa._student_p3_suspended   = False
                    self.asa._student_p2_trade_count = 0
                    self.asa._student_p3_trade_count = 0

                # ── RESTORE STUDENT PREDICTION ACCURACY LOGS ─────────────────────
                # Persisted so PAC/SGD don't lose their accuracy history on restart.
                # Without this both children must re-accumulate 50 predictions from
                # scratch after every restart before Phase 2/3 can unlock again.
                try:
                    _raw_pac_log = state.get("pac_pred_log", [])
                    _raw_sgd_log = state.get("sgd_pred_log", [])
                    self.asa._pac_pred_log = deque(
                        (bool(v) for v in _raw_pac_log), maxlen=100)
                    self.asa._sgd_pred_log = deque(
                        (bool(v) for v in _raw_sgd_log), maxlen=100)
                    _pac_acc = (sum(self.asa._pac_pred_log) / len(self.asa._pac_pred_log)
                                if self.asa._pac_pred_log else 0.0)
                    _sgd_acc = (sum(self.asa._sgd_pred_log) / len(self.asa._sgd_pred_log)
                                if self.asa._sgd_pred_log else 0.0)
                    print(
                        f"[ASA] {symbol}: pred accuracy logs restored — "
                        f"PAC n={len(self.asa._pac_pred_log)} acc={_pac_acc:.1%} | "
                        f"SGD n={len(self.asa._sgd_pred_log)} acc={_sgd_acc:.1%}"
                    )
                except Exception as _pl_err:
                    print(f"[ASA] {symbol}: pred log restore failed — {_pl_err}. Resetting.")
                    self.asa._pac_pred_log = deque(maxlen=100)
                    self.asa._sgd_pred_log = deque(maxlen=100)

                # ── RESTORE HMM REGIME OUTCOME LOG ───────────────────────────────
                # Persisted so regime gate doesn't reset on every restart.
                try:
                    _raw_regime_log = state.get("regime_outcome_log", [])
                    self.asa._regime_outcome_log = deque(
                        (e for e in _raw_regime_log
                         if isinstance(e, dict) and "regime" in e and "win" in e),
                        maxlen=500
                    )
                    _regime_counts = {}
                    for _e in self.asa._regime_outcome_log:
                        _r = _e.get("regime", "unknown")
                        _regime_counts[_r] = _regime_counts.get(_r, 0) + 1
                    print(
                        f"[ASA] {symbol}: regime outcome log restored — "
                        f"{len(self.asa._regime_outcome_log)} entries "
                        f"({_regime_counts})"
                    )
                except Exception as _rl_err:
                    print(f"[ASA] {symbol}: regime outcome log restore failed — {_rl_err}. Resetting.")
                    self.asa._regime_outcome_log = deque(maxlen=500)
            else:
                # Version changed — all state already cleared in version-change block above.
                # Do not restore stale data from a different model architecture.
                pass

            print(
                f"[ASA] ✅ Loaded {symbol} | "
                f"model_ready={self.asa.model_ready} | "
                f"threshold={self.asa._confidence_threshold:.2f} | "
                f"suspended={self.asa._suspended} | "
                f"live_updates={self.asa._live_update_count} | "
                f"mae_bull={len(self.asa._mae_bull)} mae_bear={len(self.asa._mae_bear)}"
            )
            if self.asa.model_ready:
                await notify_admin(
                    f"🤖 [ASA] ✅ {symbol} — Model Restored from DB\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔖 Version          : {curr_version}\n"
                    f"🔒 Conf Threshold   : {self.asa._confidence_threshold:.2f}\n"
                    f"🔄 Live Updates     : {self.asa._live_update_count}\n"
                    f"📈 MAE Bull Pool    : {len(self.asa._mae_bull)} samples\n"
                    f"📉 MAE Bear Pool    : {len(self.asa._mae_bear)} samples\n"
                    f"⏸️  Suspended        : {self.asa._suspended}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🏷️  Label Params     : MFE={self.asa._tuned_mfe} | "
                    f"MAE={self.asa._tuned_mae} | "
                    f"Bars={self.asa._tuned_bars}"
                    + (f"\n⚙️  Params changed — auto retrain triggered!" if params_changed else "")
                )
            elif params_changed:
                await notify_admin(
                    f"⚙️ [ASA] {symbol} — Retrain Triggered\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"📝 Changes: {', '.join(change_reasons)}\n"
                    f"⏳ Will retrain on next candle."
                )
            else:
                await notify_admin(
                    f"⚠️ [ASA] {symbol} — Restored from DB but model not ready\n"
                    f"Live Updates: {self.asa._live_update_count} | "
                    f"Suspended: {self.asa._suspended}\n"
                    f"Batch train will retry automatically after 100 new 1m bars (~1.5 hrs)."
                )
            return True

        except Exception as e:
            await notify_admin(f"[ASA LOAD ERROR] {symbol}: {e}")
            return False

    # ----------------------------------------------------------------
    # STRATEGY STATE — save / load
    # Persists all pending states and degradation flags so the bot
    # recovers fully after a restart without losing live setups.
    # Collection: strategy_state  |  Key: symbol
    # Saved: on every trade close (alongside learner) + on each new
    #        pending state being set.
    # ----------------------------------------------------------------

    @staticmethod
    def _ts_to_str(val):
        """Safely convert a Timestamp / datetime / float / str to an ISO string."""
        if val is None:
            return None
        if isinstance(val, (int, float)):
            try:
                return pd.Timestamp(val, unit='s').isoformat()
            except Exception:
                return str(val)
        try:
            return pd.Timestamp(val).isoformat()
        except Exception:
            return str(val)

    @staticmethod
    def _str_to_ts(val):
        """Restore an ISO string back to a tz-naive pandas Timestamp (or None)."""
        if val is None:
            return None
        try:
            ts = pd.Timestamp(val)
            return ts.tz_localize(None) if ts.tzinfo is not None else ts
        except Exception:
            return None

    def _serialise_pending_mss(self, p):
        """Convert _pending_mss dict to a JSON-safe form."""
        if p is None:
            return None
        return {
            "dir":          p.get("dir"),
            "created_at":   self._ts_to_str(p.get("created_at")),
            "fib_start":    p.get("fib_start"),
            "fib_end":      p.get("fib_end"),
            "timeout_mins": p.get("timeout_mins"),
            "status":       p.get("status"),
        }

    def _deserialise_pending_mss(self, d):
        """Restore a _pending_mss dict from its JSON-safe form."""
        if d is None:
            return None
        return {
            "dir":          d.get("dir"),
            "created_at":   self._str_to_ts(d.get("created_at")),
            "fib_start":    d.get("fib_start"),
            "fib_end":      d.get("fib_end"),
            "timeout_mins": d.get("timeout_mins"),
            "status":       d.get("status"),
        }

    def _serialise_pending_impulse(self, p):
        """Convert _pending_impulse_pullback dict to a JSON-safe form."""
        if p is None:
            return None
        return {
            "dir":             p.get("dir"),
            "created_at":      self._ts_to_str(p.get("created_at")),
            "outlier_bar":     p.get("outlier_bar"),   # already plain dict
            "pullback_level":  p.get("pullback_level"),
            "timeout_bars":    p.get("timeout_bars"),
            "bars_waited":     p.get("bars_waited"),
            "status":          p.get("status"),
        }

    def _deserialise_pending_impulse(self, d):
        if d is None:
            return None
        return {
            "dir":             d.get("dir"),
            "created_at":      self._str_to_ts(d.get("created_at")),
            "outlier_bar":     d.get("outlier_bar"),
            "pullback_level":  d.get("pullback_level"),
            "timeout_bars":    d.get("timeout_bars"),
            "bars_waited":     d.get("bars_waited"),
            "status":          d.get("status"),
        }

    def _schedule_state_save(self, symbol: str):
        """
        Debounced wrapper for _save_strategy_state.
        If a save is already scheduled but hasn't run yet, this call is a
        no-op — the already-scheduled task will capture the latest state
        when it runs. This prevents multiple concurrent writes racing each
        other when several state changes happen in the same bar.
        """
        if self._state_save_scheduled:
            return
        self._state_save_scheduled = True

        async def _run():
            await asyncio.sleep(0)   # yield to let all same-bar changes settle
            self._state_save_scheduled = False
            await self._save_strategy_state(symbol)

        asyncio.create_task(_run())

    async def _save_strategy_state(self, symbol: str):
        """Persist all pending states, degradation flags, and signal history."""
        try:
            state = {
                "symbol": symbol,

                # --- degradation / freeze ---
                "learning_frozen": self.learning_frozen,

                # --- signal history (win-rate tracking) ---
                "signal_history": list(self.signal_history),

                # --- 1m sweep pending state ---
                "pending_sweep":        self._pending_sweep,          # str or None
                "pending_pivot_idx":    self._ts_to_str(self._pending_pivot_idx),
                "pending_pivot_price":  self._pending_pivot_price,
                "pending_sweep_time":   self._ts_to_str(self._pending_sweep_time),
                "pending_is_pin_bar":   bool(self._pending_is_pin_bar) if self._pending_is_pin_bar is not None else None,

                # --- 1m MSS pending state ---
                "pending_mss": self._serialise_pending_mss(self._pending_mss),

                # --- impulse/pullback pending state ---
                "pending_impulse_pullback": self._serialise_pending_impulse(
                    self._pending_impulse_pullback
                ),

                # --- 5m sweep pending state (reserved for future use) ---
                # _pending_5m_sweep and related vars are initialised but not yet
                # written by live logic — omitted from persistence intentionally.
            }

            raw_bytes  = json.dumps(state, cls=_JsonSafe).encode("utf-8")
            state_b64  = base64.b64encode(gzip.compress(raw_bytes)).decode("utf-8")

            await self.db.strategy_state.update_one(
                {"symbol": symbol},
                {"$set": {
                    "symbol":     symbol,
                    "state_json": state_b64,
                    "updated_at": datetime.now(timezone.utc),
                }},
                upsert=True,
            )
            print(f"[STRATEGY STATE] ✅ Saved {symbol}")

        except Exception as e:
            await notify_admin(f"[STRATEGY STATE SAVE ERROR] {symbol}: {e}")

    async def _load_strategy_state(self, symbol: str) -> bool:
        """Restore all pending states, degradation flags, and signal history."""
        try:
            doc = await self.db.strategy_state.find_one({"symbol": symbol})
            if not doc:
                print(f"[STRATEGY STATE] ⚠️  No saved state for {symbol} — starting fresh")
                return False

            raw_bytes = gzip.decompress(base64.b64decode(doc["state_json"]))
            state     = json.loads(raw_bytes.decode("utf-8"))

            # --- degradation / freeze ---
            self.learning_frozen = bool(state.get("learning_frozen", False))

            # --- signal history ---
            raw_history = state.get("signal_history", [])
            self.signal_history = deque(raw_history, maxlen=1000)

            # --- 1m sweep pending state ---
            self._pending_sweep       = state.get("pending_sweep")
            self._pending_pivot_idx   = self._str_to_ts(state.get("pending_pivot_idx"))
            self._pending_pivot_price = state.get("pending_pivot_price")
            # Restore as float (unix seconds) — live code always treats this as a float
            # via pd.Timestamp(sweep_time, unit='s'). Using _str_to_ts would give a
            # pd.Timestamp which pandas accepts but with a silent deprecation warning.
            raw_swt = state.get("pending_sweep_time")
            if raw_swt is not None:
                try:
                    self._pending_sweep_time = pd.Timestamp(raw_swt).timestamp()
                except Exception:
                    self._pending_sweep_time = None
            else:
                self._pending_sweep_time = None
            self._pending_is_pin_bar  = state.get("pending_is_pin_bar")

            # --- 1m MSS pending state ---
            self._pending_mss = self._deserialise_pending_mss(state.get("pending_mss"))

            # Staleness check — discard pending_mss if it has already exceeded
            # its timeout. If the bot was down for longer than timeout_mins the
            # setup is no longer valid and firing it would be trading on stale
            # structure.
            if self._pending_mss is not None:
                mss_created = self._pending_mss.get("created_at")
                mss_timeout = self._pending_mss.get("timeout_mins", 40)
                if mss_created is not None:
                    age_mins = (pd.Timestamp.now() - pd.Timestamp(mss_created)).total_seconds() / 60
                    if age_mins > mss_timeout:
                        print(f"[STRATEGY STATE] ⚠️  Discarding stale pending_mss for {symbol} — age={age_mins:.1f}m > timeout={mss_timeout}m")
                        self._pending_mss = None

            # --- impulse/pullback pending state ---
            self._pending_impulse_pullback = self._deserialise_pending_impulse(
                state.get("pending_impulse_pullback")
            )

            # Staleness check — impulse pullback has a 4-bar timeout (roughly 4
            # minutes on 1m). Discard if older than that on restart.
            if self._pending_impulse_pullback is not None:
                imp_created = self._pending_impulse_pullback.get("created_at")
                if imp_created is not None:
                    age_mins = (pd.Timestamp.now() - pd.Timestamp(imp_created)).total_seconds() / 60
                    if age_mins > 4:
                        print(f"[STRATEGY STATE] ⚠️  Discarding stale pending_impulse_pullback for {symbol} — age={age_mins:.1f}m")
                        self._pending_impulse_pullback = None

            # Staleness check — pending sweep. No explicit timeout stored, use
            # a conservative 60-minute window. If the sweep pivot is older than
            # that it is safe to discard.
            if self._pending_sweep is not None and self._pending_sweep_time is not None:
                age_mins = (pd.Timestamp.now().timestamp() - self._pending_sweep_time) / 60
                if age_mins > 60:
                    print(f"[STRATEGY STATE] ⚠️  Discarding stale pending_sweep for {symbol} — age={age_mins:.1f}m")
                    self._pending_sweep       = None
                    self._pending_pivot_idx   = None
                    self._pending_pivot_price = None
                    self._pending_sweep_time  = None
                    self._pending_is_pin_bar  = None

            # --- 5m sweep pending state ---
            # Not persisted — these vars are initialised but not written by live logic yet.
            # They remain at their __init__ defaults (None) after a restart.

            print(
                f"[STRATEGY STATE] ✅ Loaded {symbol} | "
                f"frozen={self.learning_frozen} | "
                f"signal_history={len(self.signal_history)} | "
                f"pending_sweep={self._pending_sweep} | "
                f"pending_mss={self._pending_mss['dir'] if self._pending_mss else None}"
            )
            return True

        except Exception as e:
            await notify_admin(f"[STRATEGY STATE LOAD ERROR] {symbol}: {e}")
            return False

    # ----------------------------------------------------------------
    # DELETED — no longer needed, replaced by learner.update() above:
    #   _do_initial_training()
    #   do_batch_retrain()
    #   _evaluate_best_signal()
    #   _evaluate_improvement()
    # ----------------------------------------------------------------







async def track_sniper(
    signal_checker, trade_id, position_id, entry_price,
    connection, symbol, direction, trade_type, sl,
    api, account, builders, hist_dfs,
    bars_to_exit=60, atr_factor=1.5,
    vol_erratic_threshold=0.7,
    asa_trade=False,
):
    # =========================
    # HELPER FUNCTIONS
    # =========================
    def compute_atr_confirmed(df, period=14):
        if df is None or len(df) < period + 1: return None
        df_confirmed = df.iloc[:-1]
        tr = pd.concat([
            df_confirmed["high"] - df_confirmed["low"],
            (df_confirmed["high"] - df_confirmed["close"].shift(1)).abs(),
            (df_confirmed["low"] - df_confirmed["close"].shift(1)).abs()
        ], axis=1).max(axis=1)
        return float(tr.rolling(window=period).mean().iloc[-1])

    def _safe_snapshot(raw):
        try:
            df = raw.copy() if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
            if df.empty: return None
            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"], utc=True)
                df = df.set_index("time")
            return df.sort_index()
        except Exception:
            return None

    def _build_exit_features(
        df, direction, entry_price, atr_at_entry,
        mfe_pct, mae_pct, confirmed_mfe, bars_elapsed, bars_to_exit,
        current_atr, highest_high, lowest_low
    ):
        """
        Build the feature dict that ExitOnlineLearner expects.
        Called every confirmed candle close while a trade is open.
        """
        try:
            last  = df.iloc[-2]   # last CONFIRMED candle
            prev  = df.iloc[-3] if len(df) >= 3 else last

            # --- P&L state ---
            price_now = df["close"].iloc[-1]
            if direction == "bullish":
                unrealized_pnl_pct = (price_now - entry_price) / entry_price
            else:
                unrealized_pnl_pct = (entry_price - price_now) / entry_price

            # How much of the MFE peak has been given back?
            if mfe_pct > 1e-6:
                pnl_retracement_ratio = max(0.0, (mfe_pct - unrealized_pnl_pct) / mfe_pct)
            else:
                pnl_retracement_ratio = 0.0

            # --- ATR dynamics ---
            atr_expansion_ratio = current_atr / max(atr_at_entry, 1e-9)
            bar_range           = last["high"] - last["low"]
            normalized_range    = bar_range / max(current_atr, 1e-9)

            # ATR percentile: where current ATR sits in last 100 bars
            if "ATR" in df.columns:
                atr_hist       = df["ATR"].dropna().tail(100)
                atr_percentile = float((atr_hist < current_atr).mean()) if len(atr_hist) > 0 else 0.5
            else:
                atr_percentile = 0.5

            # --- Momentum ---
            rsi_col = "RSI_14" if "RSI_14" in df.columns else None
            if rsi_col:
                rsi_series = df[rsi_col].tail(21)
                rsi_mean   = rsi_series.mean()
                rsi_dev    = float(df[rsi_col].iloc[-2] - rsi_mean)
            else:
                rsi_dev = 0.0

            adx = float(df["ADX"].iloc[-2]) if "ADX" in df.columns else 0.0

            if "ema20" in df.columns and current_atr > 0:
                ema_slope_norm = float(
                    (df["ema20"].iloc[-2] - df["ema20"].iloc[-3]) / current_atr
                ) if len(df) >= 3 else 0.0
            else:
                ema_slope_norm = 0.0

            # --- Reversal candlestick patterns AGAINST the trade direction ---
            counter_dir = "bearish" if direction == "bullish" else "bullish"

            is_reversal_pin = int(signal_checker.is_pin_bar(last, counter_dir))

            prev_dict = prev.to_dict()
            last_dict = last.to_dict()
            is_reversal_engulf = int(signal_checker.is_engulfing(prev_dict, last_dict, counter_dir))

            return {
                "unrealized_pnl_pct":    float(np.clip(unrealized_pnl_pct, -1.0, 1.0)),
                "mfe_pct":               float(np.clip(mfe_pct, 0.0, 1.0)),
                "mae_pct":               float(np.clip(mae_pct, 0.0, 1.0)),
                "pnl_retracement_ratio": float(np.clip(pnl_retracement_ratio, 0.0, 1.0)),
                "bars_held_norm":        float(np.clip(bars_elapsed / max(bars_to_exit, 1), 0.0, 1.0)),
                "atr_expansion_ratio":   float(np.clip(atr_expansion_ratio, 0.0, 5.0)),
                "atr_percentile":        float(atr_percentile),
                "normalized_range":      float(np.clip(normalized_range, 0.0, 5.0)),
                "rsi_dev":               float(np.clip(rsi_dev, -50.0, 50.0)),
                "adx":                   float(np.clip(adx, 0.0, 100.0)),
                "ema_slope_norm":        float(np.clip(ema_slope_norm, -3.0, 3.0)),
                "is_reversal_pin":       is_reversal_pin,
                "is_reversal_engulf":    is_reversal_engulf,
                "direction":             1 if direction == "bullish" else 0,
            }
        except Exception as e:
            print(f"[EXIT FEATURES ERROR] {e}")
            return {f: 0.0 for f in ExitOnlineLearner.EXIT_FEATURE_NAMES}

    # =========================
    # INITIAL SETUP
    # =========================
    raw_df = get_hybrid_df(hist_dfs["1m"], builders["1m"], include_current=True)
    df = _safe_snapshot(raw_df)
    if df is None or len(df) < 15: return

    # Compute indicators on the initial snapshot so exit features have RSI/ADX/EMA
    try:
        df = compute_indicators(df)
    except Exception:
        pass

    current_atr  = compute_atr_confirmed(df) or 0.0
    atr_at_entry = current_atr   # capture ATR at the moment of entry
    entry_time   = df.index[-1]

    highest_high = entry_price
    lowest_low   = entry_price
    mfe     = 0.0
    mae     = 0.0
    confirmed_mfe = 0.0

    current_sl       = sl
    last_sl_notified = sl
    last_mfe_notified = 0.0
    bars_elapsed     = 0
    last_candle_time = df.index[-2]  # confirmed candle — avoids ghost increment on first iteration

    # For ASA trades: lock both the SL distance and the MFE target at entry
    # so neither drifts as live ATR fluctuates bar-to-bar.
    # asa_mfe_target uses _tuned_mfe so the Phase 1->2 transition fires at
    # exactly the same distance the model was trained on — consistent labelling.
    # Falls back to 2.0 ATR if the ASA has not tuned params yet (first run).
    initial_sl_dist = abs(entry_price - sl) if asa_trade else None
    _tuned_mfe_entry = getattr(getattr(signal_checker, 'asa', None), '_tuned_mfe', 2.0)
    asa_mfe_target  = current_atr * _tuned_mfe_entry if asa_trade else None  # locked at entry ATR x _tuned_mfe
    rr1_reached     = False   # True once confirmed_mfe >= asa_mfe_target

    state = "Trailing"

    # Snapshots collected every confirmed bar for retrospective exit training
    bar_snapshots: list[tuple[dict, float]] = []   # (exit_feats, unrealized_pnl_pct at that bar)
    peak_mfe_pct  = 0.0  # track peak MFE% across the whole trade

    signal_checker._tracking_active = True
    await notify_admin(
        f"🔍 **Tracking Started: {symbol}**\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Direction  : {direction.upper()}\n"
        f"Entry      : {entry_price:.5f}\n"
        f"Stop Loss  : {sl:.5f}\n"
        f"ATR        : {atr_at_entry:.5g}\n"
        f"Type       : {trade_type}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"SL updates will follow every bar until trade closes."
    )

    mfe_atr_milestones = [1.0, 2.0, 3.0, 5.0]
    mfe_pct_milestones = [0.30, 0.50, 0.85]

    # =========================
    # MAIN LOOP
    # =========================
    while True:
      try:
        raw_df = get_hybrid_df(hist_dfs["1m"], builders["1m"], include_current=True)
        df = _safe_snapshot(raw_df)
        if df is None or len(df) < 3:
            await asyncio.sleep(1); continue

        # Re-compute indicators so exit features are always fresh
        try:
            df = compute_indicators(df)
        except Exception as _ind_err:
            print(f"[TRACK] {symbol}: compute_indicators failed: {_ind_err} — skipping iteration")
            await asyncio.sleep(1)
            continue

        # 0. MANUAL CLOSE DETECTION
        # Always read from connection.terminal_state (the live object MetaApi
        # updates on reconnect) rather than the local terminal_state variable
        # which may point to a stale object after a network reconnection.
        try:
            live_positions = connection.terminal_state.positions or []
            # Guard: if the list is empty AND bars_elapsed is very low, the
            # streaming state may just not have synced yet — don't treat a
            # brand-new trade as externally closed on the first few bars.
            if len(live_positions) == 0 and bars_elapsed < 3:
                await asyncio.sleep(2)
                continue
            open_pos_ids = [
                p['id'] if isinstance(p, dict) else getattr(p, 'id', None)
                for p in live_positions
            ]
            if position_id not in open_pos_ids and len(live_positions) > 0:
                # Position genuinely gone (other positions still visible so
                # streaming state is not blank/stale).
                price = df["close"].iloc[-1]
                await _train_exit_learner_retrospectively(
                    signal_checker, symbol, bar_snapshots, peak_mfe_pct,
                    atr_at_entry=atr_at_entry, entry_price=entry_price
                )
                await signal_checker.record_trade_result(
                    trade_id, price, symbol, mfe=mfe, mae=mae,
                    time_held=bars_elapsed * 60
                )
                signal_checker._tracking_active = False
                await notify_admin(
                    f"🚪 **Tracking Ended: {symbol}**\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"Reason     : External close / broker action\n"
                    f"Last Price : {price:.5f}\n"
                    f"Final SL   : {current_sl:.5f}\n"
                    f"MFE: {confirmed_mfe:.5g} | MAE: {mae:.5g}\n"
                    f"Bars held  : {bars_elapsed}"
                )
                return
        except Exception as _pos_check_err:
            print(f"[TRACK] {symbol}: Position check error — {_pos_check_err}. Retrying in 2s.")
            await asyncio.sleep(2)
            continue

        price = df["close"].iloc[-1]
        confirmed_time = df.index[-2]

        # 1. UPDATE STATS ON CANDLE CLOSE
        _new_bar_this_iter = False
        if last_candle_time != confirmed_time:
            _new_bar_this_iter = True
            bars_elapsed += 1
            last_candle_time = confirmed_time

            c_high, c_low = df["high"].iloc[-2], df["low"].iloc[-2]
            current_atr = compute_atr_confirmed(df) or current_atr

            if direction == "bullish":
                highest_high  = max(highest_high, c_high)
                mfe           = (highest_high - entry_price) / entry_price
                mae           = max(mae, (entry_price - c_low) / entry_price)
                confirmed_mfe = max(0.0, highest_high - entry_price)
            else:
                lowest_low    = min(lowest_low, c_low)
                mfe           = (entry_price - lowest_low) / entry_price
                mae           = max(mae, (c_high - entry_price) / entry_price)
                confirmed_mfe = max(0.0, entry_price - lowest_low)

            peak_mfe_pct = max(peak_mfe_pct, mfe)

            # --- Build exit features and snapshot for later training ---
            if atr_at_entry > 0 and len(df) >= 3:
                exit_feats = _build_exit_features(
                    df, direction, entry_price, atr_at_entry,
                    mfe, mae, confirmed_mfe, bars_elapsed, bars_to_exit,
                    current_atr, highest_high, lowest_low
                )
                bar_snapshots.append((exit_feats, exit_feats["unrealized_pnl_pct"]))
            else:
                exit_feats = None

            # --- EXIT LEARNER: early exit signal ---
            # For ASA trades, suppress early exit until Phase 2 (rr1_reached).
            # The ASA was trained to reach 2 ATR MFE — cutting it short before
            # that undermines the trained reward/risk. Only allow ML exit once
            # the target is hit and we are trailing in Phase 2.
            _allow_ml_exit = (not asa_trade) or rr1_reached
            if exit_feats and signal_checker._exit_learner_gate_ready and _allow_ml_exit:
                try:
                    if signal_checker.exit_learner.should_exit_now(exit_feats):
                        close_status = await close_position_with_retry(position_id, connection, symbol)
                        if not close_status:
                            # Close failed after all retries — position still open.
                            # Do NOT record, train, or return — stay in the loop and retry next bar.
                            # Critical failure — still notify even during tracking
                            await notify_admin(
                                f"🚨 CRITICAL: {symbol} — ML exit close FAILED after all retries.\n"
                                f"Position {position_id} still open. Retrying next bar."
                            )
                            await asyncio.sleep(5)
                            continue

                        # Train exit learner retrospectively before returning
                        await _train_exit_learner_retrospectively(
                            signal_checker, symbol, bar_snapshots, peak_mfe_pct,
                            atr_at_entry=atr_at_entry, entry_price=entry_price
                        )

                        await signal_checker.record_trade_result(
                            trade_id, price, symbol, mfe=mfe, mae=mae,
                            time_held=bars_elapsed * 60
                        )
                        hold_p = signal_checker.exit_learner.predict_proba(exit_feats)
                        signal_checker._tracking_active = False
                        await notify_admin(
                            f"🏁 **Tracking Ended: {symbol}**\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"Reason     : ML Exit\n"
                            f"Final Price: {price:.5f}\n"
                            f"Final SL   : {current_sl:.5f}\n"
                            f"MFE: {confirmed_mfe:.5g} | MAE: {mae:.5g}\n"
                            f"Bars held  : {bars_elapsed}"
                        )
                        return
                except Exception as e:
                    print(f"[EXIT LEARNER ERROR] {symbol}: {e}")

        else:
            exit_feats = None

        # 2. DYNAMIC ATR TRAIL FACTOR (exit learner or fixed fallback)
        if exit_feats and signal_checker._exit_learner_gate_ready:
            try:
                dynamic_atr_factor = signal_checker.exit_learner.get_atr_multiplier(
                    exit_feats, base_factor=atr_factor
                )
            except Exception:
                dynamic_atr_factor = atr_factor
        else:
            dynamic_atr_factor = atr_factor

        # 3. TRAILING & BE LOGIC (now uses dynamic_atr_factor)
        if current_atr > 0:
            be_trigger = current_atr * 1.2

            # ASA trades: two-phase SL management.
            # _suggested_sl() = tuned_mae (0.6) + 0.15 buffer = 0.75 ATR fixed.
            #
            # Phase 1 (confirmed_mfe < asa_mfe_target):
            #   Hold the original SL untouched. The model was trained to reach
            #   2.0 ATR MFE — touching the SL before that undermines the setup.
            #
            # Phase 2 (confirmed_mfe >= asa_mfe_target = 2.0 ATR):
            #   Trail from the running extreme using exactly initial_sl_dist
            #   (0.75 ATR). Locks in profit while keeping the same risk width.
            if asa_trade and initial_sl_dist is not None:
                # Use the target locked at entry — current_atr drifts every bar
                # which would move the Phase 1→2 trigger unpredictably.
                if not rr1_reached and confirmed_mfe >= asa_mfe_target:
                    rr1_reached = True
                if not rr1_reached:
                    # Phase 1: hold original trained SL — do not touch it
                    pass
                else:
                    # Phase 2: trail by exactly the trained SL distance, no nudge
                    if direction == "bullish":
                        trail_level = highest_high - initial_sl_dist
                        current_sl  = max(current_sl, trail_level)
                    else:
                        trail_level = lowest_low + initial_sl_dist
                        current_sl  = min(current_sl, trail_level)
                # ASA trades skip the normal ATR trail block — falling into it
                # would widen/override the trained SL distance with dynamic_atr_factor.
            else:
                # Non-ASA trades: normal ATR trail + breakeven logic
                if direction == "bullish":
                    trail_level = highest_high - (current_atr * dynamic_atr_factor)
                    current_sl  = max(current_sl, trail_level)
                    if confirmed_mfe >= be_trigger:
                        be_level   = entry_price + (current_atr * 0.1)
                        current_sl = max(current_sl, be_level)
                else:
                    trail_level = lowest_low + (current_atr * dynamic_atr_factor)
                    current_sl  = min(current_sl, trail_level)
                    if confirmed_mfe >= be_trigger:
                        be_level   = entry_price - (current_atr * 0.1)
                        current_sl = min(current_sl, be_level)

        # 4. SL UPDATE — fire once per confirmed bar close during tracking
        # _new_bar_this_iter is set True inside the candle-update block above
        # and False here after the notification fires, so it only fires once
        # per bar even though the main loop polls every second.
        if _new_bar_this_iter:
            _new_bar_this_iter = False
            is_be = (direction == "bullish" and current_sl >= entry_price) or                     (direction == "bearish" and current_sl <= entry_price)
            sl_moved = abs(current_sl - last_sl_notified) / max(last_sl_notified, 1e-9) > 0.001
            sl_tag = "✅ BE" if is_be else ("📈" if direction == "bullish" else "📉")
            phase_tag = ""
            if asa_trade and initial_sl_dist is not None:
                phase_tag = " | 🔓 RR1" if rr1_reached else " | 🔒 Phase 1"
            pnl_now = ((price - entry_price) / entry_price) if direction == "bullish"                       else ((entry_price - price) / entry_price)
            await notify_admin(
                f"📍 SL Update — {symbol}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"Stop Loss  : {current_sl:.5f}{' ← moved' if sl_moved else ''}\n"
                f"Price Now  : {price:.5f}\n"
                f"Unrealised : {pnl_now:+.3%}\n"
                f"MFE        : {confirmed_mfe:.5g} | MAE: {mae:.5g}\n"
                f"Bar        : {bars_elapsed} | {sl_tag}{phase_tag}"
            )
            last_sl_notified = current_sl

        # 4b. TIMEOUT CLOSE — force exit if trade has run past bars_to_exit
        # bars_to_exit is passed as a feature hint to the exit learner but was
        # never enforced as an actual hard limit. Without this, a choppy trade
        # that never hits SL and the ML exit never fires loops forever.
        if bars_elapsed >= bars_to_exit:
            close_status = await close_position_with_retry(position_id, connection, symbol)
            if not close_status:
                # Critical failure — notify even during tracking
                await notify_admin(
                    f"🚨 CRITICAL: {symbol} — timeout close FAILED after all retries.\n"
                    f"Position {position_id} still open at bar {bars_elapsed}. Retrying next bar."
                )
                await asyncio.sleep(5)
                continue

            await _train_exit_learner_retrospectively(
                signal_checker, symbol, bar_snapshots, peak_mfe_pct,
                atr_at_entry=atr_at_entry, entry_price=entry_price
            )
            await signal_checker.record_trade_result(
                trade_id, price, symbol, mfe=mfe, mae=mae, time_held=bars_elapsed * 60
            )
            signal_checker._tracking_active = False
            await notify_admin(
                f"🏁 **Tracking Ended: {symbol}**\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"Reason     : Timeout ({bars_elapsed}/{bars_to_exit} bars)\n"
                f"Final Price: {price:.5f}\n"
                f"Final SL   : {current_sl:.5f}\n"
                f"MFE: {confirmed_mfe:.5g} | MAE: {mae:.5g}"
            )
            return

        # 5. SL HIT CHECK
        sl_hit = (direction == "bullish" and price <= current_sl) or \
                 (direction == "bearish" and price >= current_sl)

        if sl_hit:
            close_status = await close_position_with_retry(position_id, connection, symbol)
            if not close_status:
                # Close failed after all retries — position still open.
                # Do NOT record, train, or return — stay in the loop and retry next bar.
                # Critical failure — notify even during tracking
                await notify_admin(
                    f"🚨 CRITICAL: {symbol} — SL hit close FAILED after all retries.\n"
                    f"Position {position_id} still open at SL {current_sl:.5g}. Retrying next bar."
                )
                await asyncio.sleep(5)
                continue

            # Train exit learner on all bar snapshots from this trade
            await _train_exit_learner_retrospectively(
                signal_checker, symbol, bar_snapshots, peak_mfe_pct,
                atr_at_entry=atr_at_entry, entry_price=entry_price
            )

            await signal_checker.record_trade_result(
                trade_id, price, symbol, mfe=mfe, mae=mae, time_held=bars_elapsed * 60
            )

            if current_sl == sl:
                exit_tag = "Original SL Hit"
            elif (direction == "bullish" and current_sl >= entry_price) or \
                 (direction == "bearish" and current_sl <= entry_price):
                exit_tag = "Breakeven SL Hit"
            else:
                exit_tag = "Trailing SL Hit"

            signal_checker._tracking_active = False
            await notify_admin(
                f"🏁 **Tracking Ended: {symbol}**\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"Reason     : {exit_tag}\n"
                f"Final Price: {price:.5f}\n"
                f"Final SL   : {current_sl:.5g}\n"
                f"MFE: {confirmed_mfe:.5g} | MAE: {mae:.5g}\n"
                f"Bars held  : {bars_elapsed}"
            )
            return

        await asyncio.sleep(1)
      except Exception as _loop_err:
        print(f"[TRACK SNIPER LOOP ERROR] {symbol}: {_loop_err}")
        traceback.print_exc()
        # Loop errors silenced during tracking — already logged to console above
        # Only re-enable if tracking is no longer active (safety net)
        if not signal_checker._tracking_active:
            await notify_admin(f"⚠️ [Track Sniper] {symbol} loop error: {_loop_err}\nPosition {position_id} still being monitored.")
        await asyncio.sleep(2)


async def _train_exit_learner_retrospectively(
    signal_checker,
    symbol: str,
    bar_snapshots: list,
    peak_mfe_pct: float,
    atr_at_entry: float = 0.0,
    entry_price: float  = 1.0,
):
    """
    After a trade closes, iterate over every bar snapshot collected during
    the trade and train the exit learner with the correct retrospective label.

    Label = 1  → HOLD was correct (more profit remained after this bar)
    Label = 0  → EXIT was correct (this was near the peak; holding lost value)

    continuation_threshold is derived adaptively from the symbol's ATR at
    entry so fast/volatile symbols (high ATR%) get a higher threshold —
    meaning EXIT=0 labels fire earlier before sharp reversals eat profits —
    while slower symbols get a lower threshold that tolerates longer holds.

    Also persists the exit learner to MongoDB every 5 trained trades.
    """
    if not bar_snapshots:
        return

    try:
        # Adaptive threshold: ATR% of entry price, clamped [0.20, 0.50].
        # High ATR% (volatile, fast-reversing) → higher threshold → more EXIT=0 labels.
        # Low ATR%  (slow, trending)           → lower threshold  → more HOLD=1 labels.
        if entry_price > 0 and atr_at_entry > 0:
            atr_pct = atr_at_entry / entry_price
            continuation_threshold = float(np.clip(atr_pct * 10, 0.20, 0.50))
        else:
            continuation_threshold = 0.30  # safe default
        print(
            f"[EXIT LEARNER] {symbol}: continuation_threshold={continuation_threshold:.2f} "
            f"(atr_pct={atr_at_entry/max(entry_price,1e-9):.4f})"
        )
        for feats, pnl_at_bar in bar_snapshots:
            label = ExitOnlineLearner.compute_hold_label(
                pnl_at_bar, peak_mfe_pct,
                continuation_threshold=continuation_threshold
            )

            # trade_profit for the exit learner = remaining profit from this bar
            remaining_profit = peak_mfe_pct - pnl_at_bar

            signal_checker.exit_learner.update(
                feature_dict      = feats,
                trade_profit      = remaining_profit if label == 1 else -abs(pnl_at_bar),
                mae               = feats.get("mae_pct", 0.0),
                time_held_minutes = feats.get("bars_held_norm", 0.0) * 60,
            )

        # Increment AFTER processing all bar snapshots — one trade, one increment.
        # This is the counter the gate uses. Bar-level trades_seen is NOT sufficient
        # because a single trade contributes many bar updates in one call.
        signal_checker.exit_learner.completed_trades += 1

        signal_checker.exit_model_ready = signal_checker.exit_learner.normalizer.is_ready

        # Only notify when BOTH conditions are met: normalizer warm AND enough closed trades.
        # Firing on normalizer alone (10 obs) is misleading — the gate requires MIN_EXIT_TRADES.
        # A single trade with 13 bar snapshots satisfies the normalizer but the model is noise.
        if signal_checker._exit_learner_gate_ready and not signal_checker._exit_learner_ready_notified:
            await notify_admin(f"🚀 Exit Model Ready: {symbol} now uses ML-guided ATR trailing.")
            signal_checker._exit_learner_ready_notified = True

        # Persist every 5 exit trades (same cadence as entry learner).
        # Guard completed_trades > 0 to avoid a spurious save on the very first
        # call when the counter starts at 0 (0 % 5 == 0 would fire incorrectly).
        if signal_checker.exit_learner.completed_trades > 0 and signal_checker.exit_learner.completed_trades % 5 == 0:
            await signal_checker._save_exit_learner(symbol)

        print(
            f"[EXIT LEARNER] Trained on {len(bar_snapshots)} bar snapshots for {symbol} | "
            f"completed trades: {signal_checker.exit_learner.completed_trades} | "
            f"peak MFE: {peak_mfe_pct:.4f}"
        )

    except Exception as e:
        await notify_admin(f"[EXIT LEARNER TRAIN ERROR] {symbol}: {e}")
        traceback.print_exc()


async def monitor_Sniper(symbol, api, account, terminal_state, connection, trade_lock, builders, hist_dfs, db):
    signal_checker = SniperMomentumChecker(db)
    # Patch correct symbol BEFORE any DB operation so MongoDB keys and
    # Telegram notifications never use the "__unset__" placeholder.
    signal_checker.set_symbol(symbol)
    await signal_checker._load_learner(symbol)
    await signal_checker._load_exit_learner(symbol)
    await signal_checker._load_asa(symbol)
    await signal_checker._load_strategy_state(symbol)
    df_1m_init = get_hybrid_df(hist_dfs["1m"], builders["1m"], limit=5000)
    df_5m_init = get_hybrid_df(hist_dfs["5m"], builders["5m"], limit=5000)  # HMM trains on 5m — use full deque for best regime coverage
    if not df_1m_init.empty and not df_5m_init.empty:
        # Compute indicators before handing to ASA so all columns exist
        try:
            from copy import deepcopy
            df_1m_init = signal_checker.clean_tz(compute_indicators(df_1m_init.copy()))
            df_1m_init = identify_swing_points(df_1m_init)
            df_5m_init = signal_checker.clean_tz(compute_indicators(df_5m_init.copy()))
            df_5m_init = identify_swing_points(df_5m_init)
            df_5m_init = identify_fvg(df_5m_init)
            async def _train_and_save_asa():
                await notify_admin(
                    f"⏳ [ASA] {symbol} — Batch Training Started\n"
                    f"1m bars: {len(df_1m_init)} | 5m bars: {len(df_5m_init)}\n"
                    f"Training in background — result will follow shortly."
                )
                await signal_checker.asa.initial_train(df_1m_init, df_5m_init)
                # Only mark as trained and save if validation actually passed
                if signal_checker.asa.model_ready:
                    signal_checker._asa_trained = True
                    await signal_checker._save_asa(symbol)
                else:
                    # Validation failed — _asa_trained stays False so update_live
                    # retry loop can re-attempt batch train as new candles arrive.
                    # _training_in_progress is already cleared inside _batch_train's
                    # finally block so the retry loop will see False correctly.
                    await notify_admin(
                        f"⚠️ [ASA] {symbol}: initial train failed validation — retry loop active.\n"
                        f"Will automatically retry after 100 new 1m bars (~1.5 hrs).\n"
                        f"Check Telegram for [ASA BATCH TRAIN ERROR] if this persists."
                    )

            if signal_checker.asa.model_ready:
                # _load_asa succeeded with matching version — no retrain needed.
                # _batch_train's own race guard would also catch this, but skipping
                # the task entirely avoids spawning a thread and sending a misleading
                # "Batch Training Started" Telegram message on every clean restart.
                signal_checker._asa_trained = True
                print(f"[ASA] {symbol}: model loaded from DB (same version) — skipping startup retrain.")
            else:
                # Either first run, version bumped, or DB load failed —
                # kick off a full batch retrain in the background.
                # Set flag immediately before spawning so update_live retry
                # guard sees it and doesn't fire a duplicate training task
                # during the async gap before run_in_executor acquires the lock.
                signal_checker.asa._training_in_progress = True
                asyncio.create_task(_train_and_save_asa())
                signal_checker._asa_trained = False  # will flip True inside callback on success
        except Exception as _e:
            print(f"[ASA init error] {symbol}: {_e}")
   
    last_processed_time = None
    pending_trade_tracking = None
    post_trade_cooldown_until = None  # timestamp: block new entries until this candle time has passed

    while True:
        try:
            df_5m = get_hybrid_df(hist_dfs["5m"], builders["5m"], limit=1000)
            df_1m = get_hybrid_df(hist_dfs["1m"], builders["1m"], limit=1000)
            

            # 2. WARM-UP GATE (Check the actual DataFrame used for signals)
            if len(df_5m) < 100:
                if len(df_5m) % 10 == 0:
                    print(f"⏳ {symbol} Warming up: {len(df_5m)}/600 processed candles...")
                await asyncio.sleep(1)
                continue                                

            try:
                # Gate on the last CLOSED candle ([-2]) not the forming candle ([-1]).
                # Using [-1] means the loop fires on every new candle open and processes
                # a still-forming bar — effectively delaying entry by one full candle.
                # [-2] fires only when a new closed candle appears i.e. on actual close.
                if len(builders["1m"].candles) < 2:
                    await asyncio.sleep(0.5)
                    continue
                latest_builder_ts = builders["1m"].candles[-2]['bucket']  # Unix seconds int — safe for arithmetic

            except (IndexError, AttributeError):
                await asyncio.sleep(0.5)
                continue
            
            # If no new candle, yield control and wait. 
            if last_processed_time == latest_builder_ts:
                await asyncio.sleep(0.5) 
                continue
    
            # 3. PRE-CALCULATION OPTIMIZATION
            # If we already have a position, don't even bother building the DF or calculating signals.
            # IMPORTANT: do NOT stamp last_processed_time here — if the position clears on the next
            # loop iteration this candle will be processed rather than permanently skipped.
            symbol_positions = [
                p for p in (terminal_state.positions or [])
                if (p.get('symbol') if isinstance(p, dict) else getattr(p, 'symbol', None)) == symbol
            ]
            if len(symbol_positions) > 1:
                # Multiple positions — network retry duplicates. Close all but the first.
                await notify_admin(
                    f"⚠️ {symbol}: {len(symbol_positions)} open positions detected on loop check — "
                    f"closing {len(symbol_positions)-1} duplicate(s)."
                )
                for dup in symbol_positions[1:]:
                    dup_id = dup['id'] if isinstance(dup, dict) else getattr(dup, 'id', None)
                    if dup_id:
                        await close_position_with_retry(dup_id, connection, symbol)
            if len(symbol_positions) > 0:
                await asyncio.sleep(0.5)
                continue
    
            # 4. DATA PREPARATION (Only runs ONCE per new candle)
            # POST-TRADE COOLDOWN: wait 2 minutes after a trade closes before
            # scanning for a new setup on this symbol.
            if post_trade_cooldown_until is not None and latest_builder_ts <= post_trade_cooldown_until:
                await asyncio.sleep(0.5)
                continue
            if post_trade_cooldown_until is not None and latest_builder_ts > post_trade_cooldown_until:
                post_trade_cooldown_until = None  # cooldown expired

            df_1m = get_hybrid_df(hist_dfs["1m"], builders["1m"])           # 2000 bars — for signals
            df_5m = get_hybrid_df(hist_dfs["5m"], builders["5m"])           # 2000 bars — for signals
            # Full 1m history for ASA retry training (5m only needs 1000 — context lookup only)
            df_1m_asa = get_hybrid_df(hist_dfs["1m"], builders["1m"], limit=5000)
    
            if df_1m.empty or df_5m.empty:
                await asyncio.sleep(0.1)
                continue
    
            # 5. CALCULATION PHASE (High Concurrency - No Lock)
            try:
                
                # We calculate signals outside the lock so Symbols A, B, and C process in parallel
                
                signal, trade_type, trade_id, sl = await signal_checker.check_trade_signal(
                    symbol, api, account, df_1m=df_1m, df_5m=df_5m, df_1m_asa=df_1m_asa
                )
                
                # SUCCESS: Only update the gate if the calculation actually completed.
                # This ensures that if the DB or API fails, we retry the same candle.
                last_processed_time = latest_builder_ts
    
            except Exception as e:
                await notify_admin(f"❌ Critical Error in signal calculation for {symbol}: {e}")
                traceback.print_exc()
                await asyncio.sleep(2) # Back off to prevent log flooding
                continue
    
            # 6. EXECUTION PHASE (Safety Lock)
            if signal in ["bullish", "bearish"]:
                async with trade_lock:
                    # DOUBLE-CHECK: Ensure another task didn't open a trade while we were calculating
                    if len(terminal_state.positions or []) > 0:
                        print(f"⚠️ {symbol}: Signal {signal} discarded. Position already exists.")
                        continue
    
                    now_utc = datetime.now(timezone.utc)
                    print(f"\n[{now_utc}] {symbol}: Signal Confirmed. Executing Trade...")

                    # Pass stop distance and current ATR into the volume calculation
                    # so AdaptiveVolume can apply stop-distance scaling internally.
                    # Use iloc[-2] (last confirmed closed bar) — forming candle ATR
                    # can spike mid-candle, which would skew volume sizing and lock
                    # asa_mfe_target (2 ATR Phase 1→2 trigger) to an unconfirmed value.
                    entry_price_est = float(df_1m['close'].iloc[-1])
                    # df_1m here is raw OHLCV — ATR column won't exist until compute_indicators runs.
                    # Compute indicators locally so stop-distance volume scaling actually fires.
                    try:
                        _df_ind     = compute_indicators(df_1m.iloc[:-1].copy())  # exclude forming candle
                        current_atr = float(_df_ind['ATR'].iloc[-1]) if 'ATR' in _df_ind.columns else None
                    except Exception:
                        current_atr = None

                    spec = terminal_state.specification(symbol)
                    if spec is None:
                        await notify_admin(f"❌ {symbol}: symbol specification unavailable — order aborted.")
                        continue

                    if sl is None:
                        await notify_admin(f"❌ {symbol}: stop loss is None — order aborted. Check signal SL calculation.")
                        continue

                    volume = await calculate_trade_volume_1(
                        terminal_state, symbol,
                        entry_price=entry_price_est,
                        sl_price=sl,
                        current_atr=current_atr,
                    )
                    if volume is None or volume <= 0:
                        await notify_admin(f"❌ {symbol}: volume calculation returned {volume} — order aborted.")
                        continue

                    # SDK returns spec as a dict with camelCase keys — confirmed from reference bot
                    volume_step = spec["volumeStep"]
                    volume = round(volume, get_decimal_places_for_volume(volume_step))
    
                    # Order Execution
                    # Minimal call — symbol and volume only, confirmed from reference bot.
                    # No clientId, no options dict, no stop_loss — virtual SL tracked by track_sniper.
                    order_func = lambda: (
                        connection.create_market_buy_order(symbol=symbol, volume=volume)
                        if signal == "bullish"
                        else connection.create_market_sell_order(symbol=symbol, volume=volume)
                    )

                    order_result = await create_order_with_retry(
                        order_func,
                        symbol=symbol,
                        terminal_state=terminal_state,
                    )
                    # create_order_with_retry returns:
                    #   list  → Layer 2 found the position mid-retry (data already in hand)
                    #   True  → normal API success (fetch position data via wait_for_position)
                    #   False → all retries exhausted or terminal broker error
                    if order_result is False:
                        await notify_admin(f"❌ {symbol}: Order failed execution.")
                    else:
                        if isinstance(order_result, list):
                            # Layer 2 recovery — position data returned directly, skip polling
                            positions = order_result
                        else:
                            # Normal path — poll until streaming state confirms the position.
                            # Passes connection for direct broker query fallback if streaming
                            # is still delayed after the polling window expires.
                            positions = await wait_for_position(symbol, terminal_state, connection=connection)

                        if positions:
                            # ── DUPLICATE POSITION GUARD ─────────────────────────────
                            # If more than one position exists for this symbol, a previous
                            # order silently filled during a network retry. Close all extras
                            # immediately — only the first one gets tracked. This ensures
                            # no untracked positions are left running without a stop.
                            if len(positions) > 1:
                                await notify_admin(
                                    f"⚠️ {symbol}: {len(positions)} positions detected — "
                                    f"duplicate orders from network retry. Closing {len(positions)-1} extra(s)."
                                )
                                for dup in positions[1:]:
                                    dup_id = dup['id'] if isinstance(dup, dict) else getattr(dup, 'id', None)
                                    if dup_id:
                                        await close_position_with_retry(dup_id, connection, symbol)

                            pending_trade_tracking = {
                                "trade_id":   trade_id,
                                "pos_id":     positions[0]['id'] if isinstance(positions[0], dict) else positions[0].id,
                                "entry_price": positions[0]['openPrice'] if isinstance(positions[0], dict) else getattr(positions[0], 'open_price', getattr(positions[0], 'openPrice', entry_price_est)),
                                "signal":     signal,
                                "trade_type": trade_type,
                                "sl":         sl,
                            }
                        else:
                            # Exhausted streaming poll AND direct broker query — position
                            # genuinely unconfirmable. Notify and do not track to avoid
                            # operating a tracker with missing position data.
                            await notify_admin(
                                f"⚠️ {symbol}: Order placed but position unconfirmable after "
                                f"streaming poll and direct broker query.\n"
                                f"Trade ID: {trade_id} | Signal: {signal} | SL: {sl}\n"
                                f"Check broker manually — position may be open and untracked."
                            )
    
            # 7. TRADE MANAGEMENT
            if pending_trade_tracking:
                p = pending_trade_tracking
                # This task will now "own" this symbol until the trade closes
                await track_sniper(
                    signal_checker, p["trade_id"], p["pos_id"], p["entry_price"],
                    connection, symbol, p["signal"], p["trade_type"], p["sl"], 
                    api, account, builders, hist_dfs,
                    asa_trade="ASA" in str(p.get("trade_type", ""))
                )
                pending_trade_tracking = None
                # Wait for MetaApi to sync the position removal from terminal_state.
                # Without this, the pre-calculation position check on the very next
                # candle sees the stale closed position and skips signal scanning.
                # 3 seconds is enough for the streaming event to propagate.
                await asyncio.sleep(3)
                # Stamp last_processed_time to the current closed candle so the loop
                # does NOT reprocess the same candle that just closed the trade.
                # Setting None here caused the bot to re-enter on the same candle
                # immediately after a trade closed — the signal was still valid on
                # that bar so a new order fired before the next candle arrived.
                try:
                    if len(builders["1m"].candles) >= 2:
                        last_processed_time = builders["1m"].candles[-2]["bucket"]  # Unix seconds — consistent with latest_builder_ts
                except Exception:
                    pass
                # POST-TRADE COOLDOWN: wait 2 minutes (2 × 1m bars) after a trade closes
                # before scanning for a new setup on this symbol.
                # Stamped from the actual current candle — not the stale loop variable —
                # so the 2-minute window is always measured from when the trade truly closed.
                _current_ts = builders["1m"].candles[-2]["bucket"] if len(builders["1m"].candles) >= 2 else latest_builder_ts
                post_trade_cooldown_until = _current_ts + (2 * 60)  # 2 minutes in seconds
                        
        except:
            traceback.print_exc()
            
async def fetch_hybrid_data(symbol, account, timeframe, db_client=None, hist_limit=100):
    """
    Fetches historical data and initializes the CandleBuilder with restored state.
    """
    if timeframe not in TIMEFRAME_TO_SECONDS:
        raise ValueError(f"Unsupported timeframe {timeframe}")

    tf_seconds = TIMEFRAME_TO_SECONDS[timeframe]
    
    # 1. Get initial history from MetaApi
    candles = await account.get_historical_candles(
        symbol=symbol, timeframe=timeframe, limit=hist_limit
    )

    if candles:
        data = [c.to_dict() if hasattr(c, "to_dict") else c for c in candles]
        df_hist = pd.DataFrame(data)
        df_hist["time"] = pd.to_datetime(df_hist["time"], utc=True)
        df_hist.set_index("time", inplace=True)
        df_hist = df_hist[["open", "high", "low", "close", "tickVolume"]]
        df_hist = df_hist.apply(pd.to_numeric, errors="coerce")
        df_hist.sort_index(inplace=True)
    else:
        df_hist = pd.DataFrame()

    # 2. Initialize the live builder 
    builder = CandleBuilder(symbol, tf_seconds, db_client=db_client)
    
    # AUDIT FIX: We MUST await the load here.
    # If we don't, the builder will start from zero every time the bot restarts.
    if db_client is not None:
        try:
            await builder.load_from_firestore()
        except Exception as e:
            print(f"⚠️ Warning: Could not restore {symbol} {timeframe} from DB: {e}")
    
    return df_hist, builder





try:
    dns.resolver.default_resolver = dns.resolver.Resolver(configure=False)
    dns.resolver.default_resolver.nameservers = ['8.8.8.8', '8.8.4.4']
except Exception as e:
    print(f"⚠️ DNS Setup Warning: {e}")




async def Sniper_indicators(db):
    token = Token 
    account_id = Account_id
    api = MetaApi(token)
     
    try:
        # 1. Connection and Sync
        account = await api.metatrader_account_api.get_account(account_id)
        if account.state not in ['DEPLOYING', 'DEPLOYED']: 
            await account.deploy()
        
        await account.wait_connected()
        connection = account.get_streaming_connection()
        await connection.connect()
        await connection.wait_synchronized()
        
        # 2. Setup Symbols and Listener Mapping
        symbols = [ "Volatility 10 Index", "Volatility 50 Index", "Volatility 75 (1s) Index", "Volatility 75 Index"]
        symbol_data_store = {}
        builder_mapping = {}

        # CRITICAL: Attach listener FIRST so it's ready to receive data
        connection.add_synchronization_listener(MultiSymbolListener(builder_mapping))

        print("--- Initializing Symbols Concurrently ---")
        for symbol in symbols:
            # Fetch historical data (this populates your builders)
            df_hist_1m, b1 = await fetch_hybrid_data(symbol, account, "1m", db_client=db)
            df_hist_5m, b5 = await fetch_hybrid_data(symbol, account, "5m", db_client=db)
            
            builders = {"1m": b1, "5m": b5}
            
            # Update the mapping the listener is watching
            builder_mapping[symbol] = builders
            
            symbol_data_store[symbol] = {
                "builders": builders, 
                "hist_dfs": {"1m": df_hist_1m, "5m": df_hist_5m}
            }
            
            # Start the live data stream
            await connection.subscribe_to_market_data(symbol)
            print(f"✅ Syncing Live: {symbol}")

    except Exception as e:
        print(f"❌ Initialization Error: {e}")
        traceback.print_exc()
        return

    # 3. Global Trade Control
    trade_lock = asyncio.Lock()
    
    # 4. Launch Monitors for all symbols at once
    print("--- Starting Monitor Tasks ---")
    tasks = [
        asyncio.create_task(
            monitor_Sniper(
                s, api, account, connection.terminal_state, connection, 
                trade_lock, d["builders"], d["hist_dfs"], db
            )
        ) for s, d in symbol_data_store.items()
    ]
    
    # This keeps the function alive and running all symbols in parallel
    await asyncio.gather(*tasks)






async def main_price_action():
    try:
        uri = _require_env("MONGO_URI")
        
        
        # AUDITED INITIALIZATION
        client = AsyncIOMotorClient(
            uri,
            tlsCAFile=certifi.where(),
            # Increase timeout to 30s to allow for replica set discovery
            serverSelectionTimeoutMS=30000, 
            # Recommended for Motor in async loops
            connect=False 
        )
        
        db = client.NeuralFX
        
        # The 'Gatekeeper' - This will now wait up to 30s for the network
        print("Auditing Network Route to MongoDB...")
        await client.admin.command('ping')
        
        print("✅ Connection Verified. Discovering Clusters...")
        await db.models.create_index([("symbol", 1), ("reward_mae", -1)])
        
        await notify_admin("✅ Bot Online: Database Connected successfully")
        
        sniper_task = asyncio.create_task(Sniper_indicators(db))
        await asyncio.gather(sniper_task)

    except Exception as e:
        error_trace = f"❌ Network/Auth Failure: {str(e)}"
        print(error_trace)
        # We don't notify admin here because if DB is down, 
        # the network might be too unstable for Telegram.


# Handle KeyboardInterrupt for graceful shutdown
if __name__ == "__main__":
    try:
        asyncio.run(main_price_action())
    except KeyboardInterrupt:
        print("Interrupted by user.")
