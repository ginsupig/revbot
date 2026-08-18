#!/usr/bin/env python3
"""Revbot paper trading launcher (Task Scheduler compatible).

Runs the mean-reversion strategy on Alpaca paper account with real historical data.
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()

# Paper account credentials (already set in .env or environment)
os.environ["APCA_API_KEY_ID"] = os.getenv("APCA_API_KEY_ID_PAPER", os.getenv("APCA_API_KEY_ID"))
os.environ["APCA_API_SECRET_KEY"] = os.getenv("APCA_API_SECRET_KEY_PAPER", os.getenv("APCA_API_SECRET_KEY"))
os.environ["APCA_API_BASE_URL"] = "https://paper-api.alpaca.markets"

print("[Revbot] Paper trading launcher")
print(f"[Revbot] Account: {os.getenv('APCA_API_KEY_ID')}")
print(f"[Revbot] Mode: PAPER")

# Import and run the engine
try:
    from reversion_bot.service import start_service
    print("[Revbot] Starting mean-reversion service on paper...")
    start_service()
except Exception as e:
    print(f"[Revbot] ERROR: {e}")
    sys.exit(1)
