# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Zeus/Omega is an institutional SMC (Smart Money Concepts) trading bot. It connects to MetaTrader5 for live trading and exposes control via a Discord slash-command interface. The entire application lives in a single file: `bot_zeus.py`.

## Running

```powershell
# Activate venv
.venv\Scripts\Activate.ps1

# Run the bot
python bot_zeus.py
```

The bot logs to both stdout and `zeus.log` (overwritten each run — `omega.log` is an older session log kept for reference).

## Environment

- Python 3.14 (`.venv` points to `C:\Python314`)
- Dependencies: `discord.py`, `pandas`, `numpy`, `python-dotenv`, `MetaTrader5` (optional — falls back to synthetic OHLCV data when unavailable)
- The Discord token and guild ID are currently hardcoded in `bot_zeus.py` (lines 753, 991). They should be moved to a `.env` file and loaded via `load_dotenv()` (which is already imported).

## Architecture

All logic is in `bot_zeus.py`. Five classes, each with a single responsibility:

| Class | Role |
|---|---|
| `SMCEngine` | Signal generation: H1 bias → liquidity sweep → order block → FVG → entry/SL/TP |
| `RiskManager` | Per-trade lot sizing (% risk), daily and total drawdown enforcement |
| `Executor` | MT5 connection, OHLCV fetching, order lifecycle (open/close/BE/trailing) |
| `Tracker` | Closed-trade history and statistics formatting for Discord |
| `OmegaBot` | Top-level controller: wires the above together, owns Discord slash commands and async loops |

### Async loops (inside `OmegaBot.run`)

- **`trading_loop`** — fires every 5 min; iterates `PAIRS`, calls `SMCEngine.generate()`, opens trades when a valid signal is found.
- **`monitor_loop`** — fires every 15 s; checks SL/TP hits, moves stops to break-even (at RR 1.0), applies ATR trailing stop (after BE, multiplier 1.5×).

Both loops run concurrently alongside the Discord bot via `asyncio.gather`.

### Signal pipeline (`SMCEngine.generate`)

1. Determine directional bias from H1 structure (HH/HL or LH/LL) + EMA50/200 fallback
2. Detect a liquidity sweep on M5 (price pierces a recent swing, then closes back)
3. Find the last opposing order block before the sweep
4. Find the nearest fair value gap after the sweep
5. Entry = OB mid > FVG mid > market price; SL behind sweep level ± 0.5 ATR; TP = 2.5× SL distance

### MT5 fallback

When `MetaTrader5` is not importable or `mt5.initialize()` fails, `Executor` runs in simulation mode: `get_balance()` returns `10000.0`, `get_price()` returns `0.0`, and `get_ohlcv()` returns deterministic synthetic price data. Note that `BTCUSD` has no base price in `_synthetic` (it defaults to `1.0`).

## Key constants (top of `bot_zeus.py`)

| Constant | Default | Meaning |
|---|---|---|
| `PAIRS` | XAUUSD, EURUSD, GBPUSD, BTCUSD | Traded instruments |
| `RISK_PCT` | 1.5 | % of balance risked per trade |
| `MAX_TRADES` | 4 | Max simultaneous open positions |
| `MIN_RR` | 1.8 | Minimum risk/reward to take a trade |
| `COOLDOWN_SEC` | 180 | Seconds between signals on the same pair |
| `MAX_DAILY_DD` | 6.0 | Daily drawdown kill-switch (%) |
| `MAX_TOTAL_DD` | 15.0 | Total drawdown kill-switch (%) |

## Discord commands

`/start`, `/stop`, `/status`, `/trades`, `/stats`, `/balance`, `/closeall`, `/help`

Commands sync to guild ID `1483089645494603838` on bot ready. The notification channel is auto-detected as the first `TextChannel` found in any category named `scalping`, `about`, or `prime`.
