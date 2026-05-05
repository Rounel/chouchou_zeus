"""
bot_zeus.py
Bot de trading institutionnel SMC — Version Omega
Stratégie unique : Smart Money Concepts (liquidity sweep + OB + FVG)
Timeframe : M5 principal + H1 bias
Paires : XAUUSD, EURUSD, GBPUSD
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone, date
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
import os
from dotenv import load_dotenv
load_dotenv()

import discord
from discord import app_commands
from discord.ext import commands

DISCORD_TOKEN: str = os.getenv("DISCORD_TOKEN", "")

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("zeus.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

# ══════════════════════════════════════════════════════════════
# CONFIGURATION ZEUS
# ══════════════════════════════════════════════════════════════

PAIRS         = ["XAUUSD", "EURUSD", "GBPUSD", "BTCUSD"]
TF_MAIN       = "M5"
TF_BIAS       = "H1"
RISK_PCT      = 1.5        # % du capital par trade
MAX_TRADES    = 4          # positions simultanées max
MIN_RR        = 1.8        # RR minimum accepté
COOLDOWN_SEC  = 180        # 3 minutes entre signaux sur même paire
MAX_DAILY_DD  = 50.0        # drawdown journalier max %
MAX_TOTAL_DD  = 100.0       # drawdown total max %

# Sessions de trading (UTC) — London + NY uniquement
SESSIONS = [(0, 24)]

# ══════════════════════════════════════════════════════════════
# STRUCTURES DE DONNÉES
# ══════════════════════════════════════════════════════════════

@dataclass
class Trade:
    id: str
    pair: str
    direction: str        # "buy" | "sell"
    entry: float
    stop_loss: float
    take_profit: float
    lot_size: float
    open_time: datetime
    pnl: float = 0.0
    closed: bool = False
    close_time: Optional[datetime] = None
    be_activated: bool = False
    peak_price: float = 0.0   # pour trailing

@dataclass
class Signal:
    valid: bool
    direction: str
    entry: float
    stop_loss: float
    take_profit: float
    reason: str
    confidence: float = 0.0
    setup: str = ""

# ══════════════════════════════════════════════════════════════
# ANALYSE SMC INSTITUTIONNELLE
# ══════════════════════════════════════════════════════════════

class SMCEngine:
    """
    Stratégie SMC complète :
    1. Bias directionnel H1 (structure de marché)
    2. Liquidity Sweep M5 (piège retail)
    3. Order Block M5 (zone institutionnelle)
    4. Fair Value Gap M5 (déséquilibre)
    5. Entrée en confirmation de bougie
    """

    def __init__(self):
        self._last_signal: dict[str, datetime] = {}

    # ── Utilitaires ──────────────────────────────────────────

    def _ema(self, s: pd.Series, n: int) -> pd.Series:
        return s.ewm(span=n, adjust=False).mean()

    def _atr(self, df: pd.DataFrame, n: int = 14) -> float:
        h, l, c = df['high'], df['low'], df['close']
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        return float(tr.ewm(span=n, adjust=False).mean().iloc[-1])

    def _swing_highs(self, df: pd.DataFrame, n: int = 5) -> list:
        highs = df['high'].values
        return [i for i in range(n, len(highs) - n)
                if highs[i] == max(highs[i-n:i+n+1])]

    def _swing_lows(self, df: pd.DataFrame, n: int = 5) -> list:
        lows = df['low'].values
        return [i for i in range(n, len(lows) - n)
                if lows[i] == min(lows[i-n:i+n+1])]

    # ── 1. BIAS H1 ───────────────────────────────────────────

    def get_bias(self, df_h1: pd.DataFrame) -> str:
        """
        Détermine la direction institutionnelle sur H1.
        Bullish si structure HH/HL + price > EMA50.
        Bearish si structure LH/LL + price < EMA50.
        """
        if len(df_h1) < 60:
            return "neutral"

        close  = df_h1['close']
        ema50  = self._ema(close, 50).iloc[-1]
        ema200 = self._ema(close, 200).iloc[-1]
        price  = close.iloc[-1]

        sh = self._swing_highs(df_h1, n=3)
        sl = self._swing_lows(df_h1, n=3)

        bullish_structure = False
        bearish_structure = False

        if len(sh) >= 2 and len(sl) >= 2:
            # Higher Highs + Higher Lows
            if (df_h1['high'].iloc[sh[-1]] > df_h1['high'].iloc[sh[-2]] and
                    df_h1['low'].iloc[sl[-1]] > df_h1['low'].iloc[sl[-2]]):
                bullish_structure = True
            # Lower Highs + Lower Lows
            if (df_h1['high'].iloc[sh[-1]] < df_h1['high'].iloc[sh[-2]] and
                    df_h1['low'].iloc[sl[-1]] < df_h1['low'].iloc[sl[-2]]):
                bearish_structure = True

        if bullish_structure and price > ema50:
            return "bullish"
        if bearish_structure and price < ema50:
            return "bearish"

        # Fallback EMA200
        if price > ema200:
            return "bullish"
        if price < ema200:
            return "bearish"

        return "neutral"

    # ── 2. LIQUIDITY SWEEP ───────────────────────────────────

    def detect_liquidity_sweep(self, df: pd.DataFrame, bias: str) -> dict:
        """
        Détecte un sweep de liquidité (piège retail).
        Bullish  : price sweeps un swing low récent puis revient au-dessus.
        Bearish  : price sweeps un swing high récent puis revient en-dessous.
        """
        result = {"detected": False, "level": 0.0, "candle_idx": -1}
        if len(df) < 20:
            return result

        lows  = df['low'].values
        highs = df['high'].values
        closes = df['close'].values

        if bias == "bullish":
            # Cherche un swing low dans les 20 dernières bougies
            sl_idx = self._swing_lows(df.iloc[-20:], n=3)
            if not sl_idx:
                return result
            # Converti en index absolu
            base = len(df) - 20
            sl_abs = [base + i for i in sl_idx]
            level = min(df['low'].iloc[sl_abs])
            # Vérifie que la dernière bougie a percé ce niveau puis fermé au-dessus
            last_low   = lows[-1]
            last_close = closes[-1]
            prev_close = closes[-2]
            if last_low < level and last_close > level and last_close > prev_close:
                result = {"detected": True, "level": level, "candle_idx": len(df) - 1}

        elif bias == "bearish":
            sh_idx = self._swing_highs(df.iloc[-20:], n=3)
            if not sh_idx:
                return result
            base = len(df) - 20
            sh_abs = [base + i for i in sh_idx]
            level = max(df['high'].iloc[sh_abs])
            last_high  = highs[-1]
            last_close = closes[-1]
            prev_close = closes[-2]
            if last_high > level and last_close < level and last_close < prev_close:
                result = {"detected": True, "level": level, "candle_idx": len(df) - 1}

        return result

    # ── 3. ORDER BLOCK ───────────────────────────────────────

    def find_order_block(self, df: pd.DataFrame, bias: str, sweep_idx: int) -> dict:
        """
        Order Block = dernière bougie opposée avant le mouvement impulsif.
        Bullish OB : dernière bougie bearish avant un fort move up.
        Bearish OB : dernière bougie bullish avant un fort move down.
        """
        result = {"found": False, "high": 0.0, "low": 0.0, "mid": 0.0}
        if sweep_idx < 5:
            return result

        window = df.iloc[max(0, sweep_idx - 15): sweep_idx]
        if len(window) < 3:
            return result

        opens  = window['open'].values
        closes = window['close'].values
        highs  = window['high'].values
        lows   = window['low'].values

        if bias == "bullish":
            # Cherche la dernière bougie bearish (close < open) avant le sweep
            for i in range(len(window) - 1, -1, -1):
                if closes[i] < opens[i]:  # bearish candle
                    # Vérifie qu'elle est suivie d'un mouvement impulsif haussier
                    if i + 1 < len(window):
                        move = closes[i+1] - closes[i]
                        if move > 0:
                            result = {
                                "found": True,
                                "high": highs[i],
                                "low": lows[i],
                                "mid": (highs[i] + lows[i]) / 2,
                            }
                            return result

        elif bias == "bearish":
            for i in range(len(window) - 1, -1, -1):
                if closes[i] > opens[i]:  # bullish candle
                    if i + 1 < len(window):
                        move = closes[i+1] - closes[i]
                        if move < 0:
                            result = {
                                "found": True,
                                "high": highs[i],
                                "low": lows[i],
                                "mid": (highs[i] + lows[i]) / 2,
                            }
                            return result

        return result

    # ── 4. FAIR VALUE GAP ────────────────────────────────────

    def find_fvg(self, df: pd.DataFrame, bias: str, from_idx: int) -> dict:
        """
        FVG = déséquilibre entre bougie[i-1].high et bougie[i+1].low (bullish)
        ou bougie[i-1].low et bougie[i+1].high (bearish).
        """
        result = {"found": False, "top": 0.0, "bottom": 0.0, "mid": 0.0}
        window = df.iloc[max(0, from_idx): min(len(df), from_idx + 10)]
        if len(window) < 3:
            return result

        highs = window['high'].values
        lows  = window['low'].values

        for i in range(1, len(window) - 1):
            if bias == "bullish":
                gap_bottom = highs[i - 1]
                gap_top    = lows[i + 1]
                if gap_top > gap_bottom:
                    result = {
                        "found": True,
                        "top": gap_top,
                        "bottom": gap_bottom,
                        "mid": (gap_top + gap_bottom) / 2,
                    }
                    return result

            elif bias == "bearish":
                gap_top    = lows[i - 1]
                gap_bottom = highs[i + 1]
                if gap_bottom < gap_top:
                    result = {
                        "found": True,
                        "top": gap_top,
                        "bottom": gap_bottom,
                        "mid": (gap_top + gap_bottom) / 2,
                    }
                    return result

        return result

    # ── 5. GÉNÉRATION DU SIGNAL ──────────────────────────────

    def generate(self, df_m5: pd.DataFrame, df_h1: pd.DataFrame, pair: str, atr: float) -> Signal:
        """
        Pipeline complet :
        Bias H1 → Sweep → OB → FVG → Calcul SL/TP → Signal
        """

        # Cooldown par paire
        last = self._last_signal.get(pair)
        if last:
            elapsed = (_utcnow() - last).total_seconds()
            if elapsed < COOLDOWN_SEC:
                return Signal(False, "", 0, 0, 0, f"Cooldown ({int(COOLDOWN_SEC - elapsed)}s)")

        # Session active
        hour = _utcnow().hour
        in_session = any(s <= hour < e for s, e in SESSIONS)
        if not in_session:
            return Signal(False, "", 0, 0, 0, "Hors session London/NY")

        if len(df_m5) < 50 or len(df_h1) < 60:
            return Signal(False, "", 0, 0, 0, "Données insuffisantes")

        # 1. Bias
        bias = self.get_bias(df_h1)
        if bias == "neutral":
            return Signal(False, "", 0, 0, 0, "Bias H1 neutre")

        # 2. Liquidity Sweep
        sweep = self.detect_liquidity_sweep(df_m5, bias)
        if not sweep["detected"]:
            return Signal(False, "", 0, 0, 0, f"Pas de sweep ({bias})")

        # 3. Order Block
        ob = self.find_order_block(df_m5, bias, sweep["candle_idx"])

        # 4. FVG
        fvg = self.find_fvg(df_m5, bias, sweep["candle_idx"])

        # 5. Zone d'entrée : OB en priorité, sinon FVG, sinon prix actuel
        price = df_m5['close'].iloc[-1]

        confidence = 0.5
        setup_parts = [f"Bias {bias.upper()}", "Sweep"]

        if ob["found"]:
            entry = ob["mid"] if bias == "bullish" else ob["mid"]
            confidence += 0.25
            setup_parts.append("OB")
        elif fvg["found"]:
            entry = fvg["mid"]
            confidence += 0.15
            setup_parts.append("FVG")
        else:
            entry = price
            setup_parts.append("Market")

        if fvg["found"] and ob["found"]:
            confidence += 0.10  # double confirmation
            setup_parts.append("FVG")

        # 6. Stop Loss — derrière le sweep (invalidation institutionnelle)
        if bias == "bullish":
            sl = sweep["level"] - atr * 0.5
            direction = "buy"
        else:
            sl = sweep["level"] + atr * 0.5
            direction = "sell"

        # 7. Take Profit — prochain niveau de liquidité (swing opposé)
        sl_dist = abs(entry - sl)
        if sl_dist < atr * 0.1:
            return Signal(False, "", 0, 0, 0, "SL trop proche")

        tp = entry + sl_dist * 2.5 if direction == "buy" else entry - sl_dist * 2.5

        # Vérification RR
        rr = abs(tp - entry) / abs(entry - sl)
        if rr < MIN_RR:
            return Signal(False, "", 0, 0, 0, f"RR insuffisant ({rr:.1f})")

        confidence = min(0.95, confidence)
        setup = " + ".join(setup_parts)

        logger.info(f"[SMC] {pair} {direction.upper()} | entry={entry:.5f} | "
                    f"SL={sl:.5f} | TP={tp:.5f} | RR={rr:.1f} | conf={confidence:.0%} | {setup}")

        return Signal(
            valid=True,
            direction=direction,
            entry=entry,
            stop_loss=sl,
            take_profit=tp,
            reason=setup,
            confidence=confidence,
            setup=setup,
        )

# ══════════════════════════════════════════════════════════════
# GESTION DU RISQUE
# ══════════════════════════════════════════════════════════════

class RiskManager:

    def __init__(self, balance: float):
        self.peak_balance    = balance
        self.daily_start_bal = balance
        self.daily_pnl       = 0.0
        self.last_reset_date = date.today()
        self.active          = True

    def reset_daily(self, balance: float):
        today = date.today()
        if self.last_reset_date != today:
            self.daily_start_bal = balance
            self.daily_pnl       = 0.0
            self.last_reset_date = today
            logger.info(f"[Risk] Reset journalier | Balance={balance:.2f}$")

    def update_peak(self, balance: float):
        if balance > self.peak_balance:
            self.peak_balance = balance

    def check_drawdown(self, balance: float) -> tuple[bool, str]:
        self.update_peak(balance)
        # Drawdown journalier
        daily_dd = (self.daily_start_bal - balance) / self.daily_start_bal * 100
        if daily_dd >= MAX_DAILY_DD:
            return False, f"DD journalier {daily_dd:.1f}% ≥ {MAX_DAILY_DD}%"
        # Drawdown total
        total_dd = (self.peak_balance - balance) / self.peak_balance * 100
        if total_dd >= MAX_TOTAL_DD:
            return False, f"DD total {total_dd:.1f}% ≥ {MAX_TOTAL_DD}%"
        return True, "OK"

    def record_pnl(self, pnl: float):
        self.daily_pnl += pnl

    def calc_lot_size(self, balance: float, entry: float, sl: float, pair: str) -> float:
        """
        Calcule le lot size selon le risque % du capital.
        Adapté pour XAUUSD (pip value différent) et forex.
        """
        risk_amount = balance * RISK_PCT / 100
        sl_pips = abs(entry - sl)

        if sl_pips == 0:
            return 0.01

        # Valeur pip selon la paire
        if pair == "XAUUSD":
            pip_value = 10.0   # 1 lot = 100oz, pip = 0.01$ → $10/pip pour XAUUSD
            lot = risk_amount / (sl_pips * 100 * pip_value / 10)
        else:
            pip_value = 10.0   # 1 lot forex standard = $10/pip
            lot = risk_amount / (sl_pips * 10000 * pip_value / 10000)

        min_lot = 0.5 if pair == "XAUUSD" else 0.01
        lot = round(max(min_lot, min(lot, 5.0)), 2)
        return lot

# ══════════════════════════════════════════════════════════════
# EXÉCUTEUR MT5
# ══════════════════════════════════════════════════════════════

class Executor:

    def __init__(self):
        self.open_trades: dict[str, Trade] = {}
        self._mt5 = None
        self._connect_mt5()

    def _connect_mt5(self):
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                self._mt5 = mt5
                logger.info("[MT5] Connecté")
            else:
                logger.warning("[MT5] Non disponible — mode simulation")
        except Exception:
            logger.warning("[MT5] Import échoué — mode simulation")

    def get_balance(self) -> float:
        if self._mt5:
            info = self._mt5.account_info()
            return float(info.balance) if info else 0.0
        return 10000.0  # simulation

    def get_price(self, pair: str) -> float:
        if self._mt5:
            tick = self._mt5.symbol_info_tick(pair)
            return float(tick.bid) if tick else 0.0
        return 0.0

    def get_ohlcv(self, pair: str, timeframe: str, bars: int = 300) -> Optional[pd.DataFrame]:
        if not self._mt5:
            return self._synthetic(pair, bars)
        tf_map = {
            "M1": self._mt5.TIMEFRAME_M1, "M5": self._mt5.TIMEFRAME_M5,
            "M15": self._mt5.TIMEFRAME_M15, "H1": self._mt5.TIMEFRAME_H1,
            "H4": self._mt5.TIMEFRAME_H4,  "D1": self._mt5.TIMEFRAME_D1,
        }
        tf = tf_map.get(timeframe, self._mt5.TIMEFRAME_M5)
        rates = self._mt5.copy_rates_from_pos(pair, tf, 0, bars)
        if rates is None or len(rates) == 0:
            return self._synthetic(pair, bars)
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.rename(columns={"tick_volume": "volume"})
        return df[['time', 'open', 'high', 'low', 'close', 'volume']]

    def _synthetic(self, pair: str, bars: int) -> pd.DataFrame:
        base = {"XAUUSD": 2350.0, "EURUSD": 1.085, "GBPUSD": 1.270}.get(pair, 1.0)
        np.random.seed(hash(pair) % 1000)
        r = np.random.normal(0, 0.001, bars)
        c = base * np.cumprod(1 + r)
        h = c * (1 + np.abs(np.random.normal(0, 0.0003, bars)))
        l = c * (1 - np.abs(np.random.normal(0, 0.0003, bars)))
        o = np.roll(c, 1); o[0] = c[0]
        v = np.random.randint(100, 5000, bars).astype(float)
        return pd.DataFrame({'time': pd.date_range(end=_utcnow(), periods=bars, freq='5min'),
                             'open': o, 'high': h, 'low': l, 'close': c, 'volume': v})

    def open_trade(self, pair: str, direction: str, entry: float,
                   sl: float, tp: float, lot: float) -> Optional[Trade]:
        if self._mt5:
            import MetaTrader5 as mt5
            order_type = mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL
            request = {
                "action":    mt5.TRADE_ACTION_DEAL,
                "symbol":    pair,
                "volume":    lot,
                "type":      order_type,
                "price":     entry,
                "sl":        sl,
                "tp":        tp,
                "deviation": 20,
                "magic":     20240101,
                "comment":   "zeus_smc",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                trade_id = str(result.order)
            else:
                logger.error(f"[MT5] Erreur ordre : {result}")
                return None
        else:
            trade_id = str(uuid.uuid4())[:8]

        trade = Trade(
            id=trade_id, pair=pair, direction=direction,
            entry=entry, stop_loss=sl, take_profit=tp,
            lot_size=lot, open_time=_utcnow(), peak_price=entry,
        )
        self.open_trades[trade_id] = trade
        logger.info(f"[Trade] OUVERT {pair} {direction.upper()} @ {entry} | "
                    f"SL={sl} TP={tp} lot={lot}")
        return trade

    def check_sl_tp(self, pair: str, price: float) -> list[Trade]:
        closed = []
        for tid, trade in list(self.open_trades.items()):
            if trade.pair != pair or trade.closed:
                continue
            hit_sl = hit_tp = False
            if trade.direction == "buy":
                hit_sl = price <= trade.stop_loss
                hit_tp = price >= trade.take_profit
            else:
                hit_sl = price >= trade.stop_loss
                hit_tp = price <= trade.take_profit

            if hit_sl or hit_tp:
                close_price = trade.stop_loss if hit_sl else trade.take_profit
                pnl_pips = (close_price - trade.entry) if trade.direction == "buy" \
                           else (trade.entry - close_price)
                pip_val = 10.0
                trade.pnl = pnl_pips * trade.lot_size * (100 if pair == "XAUUSD" else 10000) * pip_val / (
                    100 if pair == "XAUUSD" else 10000)
                trade.closed = True
                trade.close_time = _utcnow()
                del self.open_trades[tid]
                closed.append(trade)
                logger.info(f"[Trade] FERMÉ {pair} {'TP' if hit_tp else 'SL'} | PnL={trade.pnl:+.2f}$")
        return closed

    def apply_break_even(self, pair: str, price: float, rr_trigger: float = 1.0) -> list[Trade]:
        moved = []
        for trade in self.open_trades.values():
            if trade.pair != pair or trade.be_activated or trade.closed:
                continue
            sl_dist = abs(trade.entry - trade.stop_loss)
            if trade.direction == "buy":
                profit_dist = price - trade.entry
                if profit_dist >= sl_dist * rr_trigger:
                    trade.stop_loss = trade.entry + 0.0001
                    trade.be_activated = True
                    moved.append(trade)
            else:
                profit_dist = trade.entry - price
                if profit_dist >= sl_dist * rr_trigger:
                    trade.stop_loss = trade.entry - 0.0001
                    trade.be_activated = True
                    moved.append(trade)
        return moved

    def apply_trailing(self, pair: str, price: float, atr: float, mult: float = 1.5) -> list[Trade]:
        moved = []
        for trade in self.open_trades.values():
            if trade.pair != pair or not trade.be_activated or trade.closed:
                continue
            trail_dist = atr * mult
            if trade.direction == "buy":
                new_sl = price - trail_dist
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl
                    trade.peak_price = max(trade.peak_price, price)
                    moved.append(trade)
            else:
                new_sl = price + trail_dist
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl
                    trade.peak_price = min(trade.peak_price, price)
                    moved.append(trade)
        return moved

    def get_open_trades(self) -> list[Trade]:
        return list(self.open_trades.values())

    def close_all(self, prices: dict) -> list[Trade]:
        closed = []
        for tid, trade in list(self.open_trades.items()):
            price = prices.get(trade.pair, trade.entry)
            pnl_pips = (price - trade.entry) if trade.direction == "buy" \
                       else (trade.entry - price)
            trade.pnl = pnl_pips * trade.lot_size * 10
            trade.closed = True
            trade.close_time = _utcnow()
            closed.append(trade)
        self.open_trades.clear()
        return closed

# ══════════════════════════════════════════════════════════════
# PERFORMANCE TRACKER
# ══════════════════════════════════════════════════════════════

class Tracker:

    def __init__(self):
        self.trades: list[Trade] = []

    def record(self, trade: Trade):
        self.trades.append(trade)

    def stats(self) -> dict:
        if not self.trades:
            return {"total": 0, "wins": 0, "losses": 0, "wr": 0.0,
                    "pnl": 0.0, "pf": 0.0, "avg_win": 0.0, "avg_loss": 0.0}
        wins   = [t for t in self.trades if t.pnl > 0]
        losses = [t for t in self.trades if t.pnl <= 0]
        gross_win  = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        return {
            "total":    len(self.trades),
            "wins":     len(wins),
            "losses":   len(losses),
            "wr":       round(len(wins) / len(self.trades) * 100, 1),
            "pnl":      round(sum(t.pnl for t in self.trades), 2),
            "pf":       round(gross_win / gross_loss, 2) if gross_loss > 0 else 99.0,
            "avg_win":  round(gross_win / len(wins), 2) if wins else 0.0,
            "avg_loss": round(gross_loss / len(losses), 2) if losses else 0.0,
        }

    def daily_pnl(self) -> float:
        today = date.today()
        return sum(t.pnl for t in self.trades
                   if t.close_time and t.close_time.date() == today)

    def format_trade(self, trade: Trade, opened: bool) -> str:
        icon = "📈" if trade.direction == "buy" else "📉"
        if opened:
            rr = abs(trade.take_profit - trade.entry) / abs(trade.entry - trade.stop_loss)
            return (
                f"{icon} **TRADE OUVERT** — `{trade.pair}`\n"
                f"Direction : `{trade.direction.upper()}`\n"
                f"Entrée : `{trade.entry}`\n"
                f"SL : `{trade.stop_loss}` | TP : `{trade.take_profit}`\n"
                f"Lot : `{trade.lot_size}` | RR : `{rr:.1f}`\n"
                f"⏱ `{trade.open_time.strftime('%H:%M UTC')}`"
            )
        else:
            emoji = "✅" if trade.pnl > 0 else "❌"
            return (
                f"{emoji} **TRADE FERMÉ** — `{trade.pair}`\n"
                f"Direction : `{trade.direction.upper()}`\n"
                f"PnL : `{trade.pnl:+.2f}$`\n"
                f"⏱ `{trade.close_time.strftime('%H:%M UTC')}`"
            )

    def format_stats(self) -> str:
        s = self.stats()
        return (
            f"📊 **Statistiques Omega**\n"
            f"{'─'*28}\n"
            f"Trades : `{s['total']}` | Wins : `{s['wins']}` | Losses : `{s['losses']}`\n"
            f"Win Rate : `{s['wr']}%`\n"
            f"PnL Total : `{s['pnl']:+.2f}$`\n"
            f"Profit Factor : `{s['pf']}`\n"
            f"Avg Win : `{s['avg_win']:.2f}$` | Avg Loss : `{s['avg_loss']:.2f}$`\n"
            f"PnL Aujourd'hui : `{self.daily_pnl():+.2f}$`"
        )

# ══════════════════════════════════════════════════════════════
# BOT ZEUS — CONTRÔLEUR PRINCIPAL
# ══════════════════════════════════════════════════════════════

class OmegaBot:

    def __init__(self):
        self.running   = False
        self.pairs     = PAIRS
        self.executor  = Executor()
        self.smc       = SMCEngine()
        self.tracker   = Tracker()
        balance        = self.executor.get_balance()
        self.risk      = RiskManager(balance)
        self.discord_iface = self._setup_discord()
        self._notif_channel = None
        logger.info(f"[Omega] Initialisé | Balance={balance:.2f}$ | Paires={self.pairs}")

    # ── Discord setup ─────────────────────────────────────────

    def _setup_discord(self):
        intents = discord.Intents.default()
        bot = commands.Bot(command_prefix="/", intents=intents, help_command=None)
        tree = bot.tree
        zeus = self

        @bot.event
        async def on_ready():
            logger.info(f"[Discord] Connecté : {bot.user}")
            guild_id = 1483089645494603838
            if guild_id:
                guild_obj = discord.Object(id=int(guild_id))
                tree.copy_global_to(guild=guild_obj)
                synced = await tree.sync(guild=guild_obj)
            else:
                synced = await tree.sync()
            logger.info(f"[Discord] {len(synced)} commandes synchronisées")
            # Canal de notification
            for guild in bot.guilds:
                for cat in guild.categories:
                    if cat.name.lower() in ("scalping", "about", "prime"):
                        for ch in cat.channels:
                            if isinstance(ch, discord.TextChannel):
                                zeus._notif_channel = ch
                                break

        @tree.command(name="start", description="Démarrer le bot Omega")
        async def cmd_start(interaction: discord.Interaction):
            zeus.running = True
            balance = zeus.executor.get_balance()
            await interaction.response.send_message(
                f"🚀 **Omega démarré**\n"
                f"💰 Balance : `{balance:.2f}$`\n"
                f"💱 Paires : `{', '.join(zeus.pairs)}`\n"
                f"⚡ Stratégie : `SMC Institutionnel M5+H1`\n"
                f"⚖️ Risque : `{RISK_PCT}%` par trade\n"
                f"🎯 RR min : `{MIN_RR}`"
            )

        @tree.command(name="stop", description="Arrêter le bot Omega")
        async def cmd_stop(interaction: discord.Interaction):
            zeus.running = False
            await interaction.response.send_message("⏹ **Omega arrêté.** Positions ouvertes conservées.")

        @tree.command(name="status", description="État du bot")
        async def cmd_status(interaction: discord.Interaction):
            balance = zeus.executor.get_balance()
            trades  = zeus.executor.get_open_trades()
            ok, reason = zeus.risk.check_drawdown(balance)
            dd_daily = (zeus.risk.daily_start_bal - balance) / zeus.risk.daily_start_bal * 100
            dd_total = (zeus.risk.peak_balance - balance) / zeus.risk.peak_balance * 100
            await interaction.response.send_message(
                f"📊 **Statut Omega**\n"
                f"{'🟢 Actif' if zeus.running else '🔴 Stoppé'}\n\n"
                f"💰 Balance : `{balance:.2f}$`\n"
                f"📂 Trades ouverts : `{len(trades)}`\n"
                f"📉 DD Jour : `{dd_daily:.1f}%` / `{MAX_DAILY_DD}%`\n"
                f"📉 DD Total : `{dd_total:.1f}%` / `{MAX_TOTAL_DD}%`\n\n"
                + zeus.tracker.format_stats()
            )

        @tree.command(name="trades", description="Positions ouvertes")
        async def cmd_trades(interaction: discord.Interaction):
            trades = zeus.executor.get_open_trades()
            if not trades:
                await interaction.response.send_message("📭 Aucun trade ouvert.")
                return
            lines = ["📋 **Positions ouvertes :**\n"]
            for t in trades:
                icon = "📈" if t.direction == "buy" else "📉"
                rr = abs(t.take_profit - t.entry) / abs(t.entry - t.stop_loss)
                lines.append(
                    f"{icon} `{t.id}` — **{t.pair}** {t.direction.upper()} @ `{t.entry}`\n"
                    f"   SL `{t.stop_loss:.5f}` | TP `{t.take_profit:.5f}` | RR `{rr:.1f}`\n"
                    f"   BE : {'✅' if t.be_activated else '⏳'}"
                )
            await interaction.response.send_message("\n".join(lines))

        @tree.command(name="stats", description="Statistiques complètes")
        async def cmd_stats(interaction: discord.Interaction):
            await interaction.response.send_message(zeus.tracker.format_stats())

        @tree.command(name="balance", description="Solde du compte")
        async def cmd_balance(interaction: discord.Interaction):
            bal = zeus.executor.get_balance()
            await interaction.response.send_message(f"💰 **Balance :** `{bal:.2f}$`")

        @tree.command(name="closeall", description="Fermer toutes les positions manuellement")
        async def cmd_closeall(interaction: discord.Interaction):
            prices = {}
            for pair in zeus.pairs:
                prices[pair] = zeus.executor.get_price(pair) or 0.0
            closed = zeus.executor.close_all(prices)
            total_pnl = sum(t.pnl for t in closed)
            for t in closed:
                zeus.tracker.record(t)
                zeus.risk.record_pnl(t.pnl)
            await interaction.response.send_message(
                f"🔒 **{len(closed)} positions fermées** | PnL : `{total_pnl:+.2f}$`"
            )

        @tree.command(name="help", description="Liste des commandes")
        async def cmd_help(interaction: discord.Interaction):
            await interaction.response.send_message(
                "🤖 **Omega — Commandes**\n\n"
                "`/start` — Démarrer\n"
                "`/stop` — Arrêter\n"
                "`/status` — État complet + stats\n"
                "`/trades` — Positions ouvertes\n"
                "`/stats` — Statistiques détaillées\n"
                "`/balance` — Solde\n"
                "`/closeall` — Fermer toutes les positions\n"
                "`/help` — Cette aide\n\n"
                "**Stratégie active :** SMC Institutionnel (Bias H1 + Sweep + OB + FVG)\n"
                "**Timeframe :** M5 signal | H1 bias\n"
                "**Sessions :** London (7h-12h) + New York (13h-18h) UTC",
                ephemeral=True
            )

        return bot

    # ── Notification ──────────────────────────────────────────

    async def notify(self, msg: str):
        if self._notif_channel:
            try:
                await self._notif_channel.send(msg)
            except Exception as e:
                logger.error(f"[Discord] Erreur notif : {e}")
        logger.info(f"[Notif] {msg[:80]}")

    # ── Boucle principale ─────────────────────────────────────

    async def trading_loop(self):
        logger.info("[Omega] Boucle de trading démarrée")
        while True:
            await asyncio.sleep(300)  # toutes les 5 minutes (M5)
            if not self.running:
                continue
            try:
                balance = self.executor.get_balance()
                self.risk.reset_daily(balance)

                # Vérification drawdown global
                ok, reason = self.risk.check_drawdown(balance)
                if not ok:
                    self.running = False
                    await self.notify(f"🚨 **PROTECTION ACTIVÉE** — {reason}\nBot arrêté.")
                    continue

                for pair in self.pairs:
                    await self._process_pair(pair, balance)

            except Exception as e:
                logger.error(f"[Omega] Erreur boucle : {e}", exc_info=True)

    async def _process_pair(self, pair: str, balance: float):
        try:
            # Limite trades simultanés
            open_count = len(self.executor.open_trades)
            if open_count >= MAX_TRADES:
                return

            # Données
            df_m5 = self.executor.get_ohlcv(pair, "M5", bars=300)
            df_h1 = self.executor.get_ohlcv(pair, "H1", bars=300)
            if df_m5 is None or df_h1 is None:
                return

            atr = SMCEngine()._atr(df_m5, 14)

            # Signal SMC
            signal = self.smc.generate(df_m5, df_h1, pair, atr)

            if not signal.valid:
                logger.debug(f"[Omega] {pair} — {signal.reason}")
                return

            # Pas de doublon direction/paire
            for t in self.executor.get_open_trades():
                if t.pair == pair and t.direction == signal.direction:
                    return

            # Lot size
            lot = self.risk.calc_lot_size(balance, signal.entry, signal.stop_loss, pair)

            # Exécution
            trade = self.executor.open_trade(
                pair=pair,
                direction=signal.direction,
                entry=signal.entry,
                sl=signal.stop_loss,
                tp=signal.take_profit,
                lot=lot,
            )

            if trade:
                self.smc._last_signal[pair] = _utcnow()
                notif = self.tracker.format_trade(trade, opened=True)
                notif += f"\n🔍 Setup : `{signal.setup}`"
                notif += f"\n🎯 Confidence : `{signal.confidence:.0%}`"
                await self.notify(notif)

        except Exception as e:
            logger.error(f"[Omega] Erreur {pair} : {e}", exc_info=True)

    # ── Boucle surveillance 15s ───────────────────────────────

    async def monitor_loop(self):
        while True:
            await asyncio.sleep(15)
            if not self.running:
                continue
            try:
                for pair in self.pairs:
                    df = self.executor.get_ohlcv(pair, "M5", bars=20)
                    if df is None or len(df) < 2:
                        continue
                    price = float(df['close'].iloc[-1])
                    atr   = SMCEngine()._atr(df, 14)

                    # SL/TP check
                    closed = self.executor.check_sl_tp(pair, price)
                    for trade in closed:
                        self.tracker.record(trade)
                        self.risk.record_pnl(trade.pnl)
                        await self.notify(self.tracker.format_trade(trade, opened=False))

                    # Break-even à RR 1.0
                    for t in self.executor.apply_break_even(pair, price, rr_trigger=1.0):
                        await self.notify(
                            f"🎯 **Break-Even activé** `{t.id}` {t.pair} → SL @ `{t.stop_loss:.5f}`"
                        )

                    # Trailing stop ATR ×1.5 (après BE)
                    for t in self.executor.apply_trailing(pair, price, atr, mult=1.5):
                        logger.debug(f"[Trail] {t.pair} SL → {t.stop_loss:.5f}")

            except Exception as e:
                logger.error(f"[Monitor] Erreur : {e}", exc_info=True)

    # ── Lancement ─────────────────────────────────────────────

    def run(self):
        async def main():
            async with self.discord_iface:
                await asyncio.gather(
                    self.discord_iface.start(DISCORD_TOKEN),
                    self.trading_loop(),
                    self.monitor_loop(),
                )
        asyncio.run(main())


if __name__ == "__main__":
    bot = OmegaBot()
    bot.run()
