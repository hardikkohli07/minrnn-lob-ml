"""
Record (and optionally score) live NSE 5-level depth from Kite Connect.

  python -m live.collect_kite --symbols RELIANCE HDFCBANK INFY TCS --out recordings
  python -m live.collect_kite --symbols RELIANCE INFY --out recordings \
        --ckpt results/nse/minlstm_nse_k50.pt --pred-out live_preds

Read-only: subscribes to 'full' mode ticks and writes files. It never places orders.
Records only the continuous session 09:15-15:30 IST (weekdays) unless --all-hours is given.
Stops by itself at 15:30 IST. Stay under ~100 symbols per process on a laptop.
"""
import argparse
import os
import signal
import sys
import time

from .kite_login import load_access_token
from .scorer import LiveScorer
from .ticks import IST, SESSION_CLOSE, TickHandler, in_session
from datetime import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True, help="NSE trading symbols, e.g. RELIANCE INFY")
    ap.add_argument("--exchange", default="NSE")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--ckpt", default=None, help="also score every event with this checkpoint")
    ap.add_argument("--pred-out", default="live_preds")
    ap.add_argument("--all-hours", action="store_true", help="ignore the 09:15-15:30 session filter (testing)")
    a = ap.parse_args()

    from kiteconnect import KiteConnect, KiteTicker
    api_key = os.environ.get("KITE_API_KEY") or sys.exit("set KITE_API_KEY")
    token = load_access_token()
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(token)

    want = set(a.symbols)
    t2s = {i["instrument_token"]: i["tradingsymbol"] for i in kite.instruments(a.exchange)
           if i["tradingsymbol"] in want and i.get("instrument_type") == "EQ"
           and i.get("segment", a.exchange) == a.exchange}
    missing = want - set(t2s.values())
    if missing:
        print("WARNING: not found as NSE equities:", sorted(missing))
    if not t2s:
        sys.exit("no instruments to subscribe to")
    print("Subscribing to:", sorted(t2s.values()))

    scorer = LiveScorer(a.ckpt) if a.ckpt else None
    handler = TickHandler(t2s, a.out, scorer, a.pred_out, all_hours=a.all_hours)
    kws = KiteTicker(api_key, token)
    tokens = list(t2s)
    kws.on_ticks = lambda ws, ticks: handler.on_ticks(ticks)

    def on_connect(ws, resp):
        ws.subscribe(tokens)
        ws.set_mode(ws.MODE_FULL, tokens)
        print("connected; subscribed in FULL mode", flush=True)
    kws.on_connect = on_connect
    kws.on_close = lambda ws, code, reason: print("closed:", code, reason, flush=True)
    kws.on_error = lambda ws, code, reason: print("error:", code, reason, flush=True)
    kws.on_reconnect = lambda ws, n: print("reconnecting, attempt", n, flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    kws.connect(threaded=True)
    try:
        while not stop["flag"]:
            time.sleep(1)
            now = datetime.now(IST)
            if not a.all_hours and now.time() >= SESSION_CLOSE and now.hour < 23:
                print("Session over (15:30 IST); stopping.")
                break
    finally:
        try:
            kws.close()
        except Exception:
            pass
        handler.close()
        print("Saved. Events per symbol:", handler.counts)


if __name__ == "__main__":
    main()
