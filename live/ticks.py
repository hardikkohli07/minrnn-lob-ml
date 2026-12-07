"""
Kite tick -> canonical LOB event, plus the on-disk recording format.

Kite 'full' mode tick (verified against kiteconnect/ticker.py, v5.x):
  tick["depth"] = {"buy": [{"price","quantity","orders"} x5], "sell": [... x5]}
  tick["exchange_timestamp"] has ONE-SECOND resolution (datetime.fromtimestamp of an int, in the *machine's*
  local timezone), so we also record the local receive time (ts_recv, epoch seconds) and use that
  for the session filter, which makes the recorder independent of the machine's timezone.
"""
import csv
import os
import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import numpy as np

IST = ZoneInfo("Asia/Kolkata")
LEVELS = 5
COLUMNS = (["ts_recv", "ltp"]
           + [f"{s}{i}" for i in range(1, LEVELS + 1) for s in ("a_p", "a_v", "b_p", "b_v")]
           + ["ts_exch"])
SESSION_OPEN, SESSION_CLOSE = dtime(9, 15, 0), dtime(15, 30, 0)


def tick_to_event(tick):
    """-> (5, 4) array [ask_p, ask_v, bid_p, bid_v] per level, or None if the tick has no 5-level depth."""
    depth = tick.get("depth")
    if not depth:
        return None
    sell, buy = depth.get("sell", []), depth.get("buy", [])
    if len(sell) < LEVELS or len(buy) < LEVELS:
        return None
    ev = np.zeros((LEVELS, 4))
    for i in range(LEVELS):
        ev[i] = (sell[i]["price"], sell[i]["quantity"], buy[i]["price"], buy[i]["quantity"])
    return ev


def in_session(now_ts):
    t = datetime.fromtimestamp(now_ts, IST)
    return t.weekday() < 5 and SESSION_OPEN <= t.time() < SESSION_CLOSE


def ist_date(ts):
    return datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d")


class RecordingWriter:
    """Append-only CSV per (symbol, IST date): <dir>/<SYMBOL>_<YYYY-MM-DD>.csv"""

    def __init__(self, out_dir, symbol, day, flush_every=200):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"{symbol}_{day}.csv")
        new = not os.path.exists(self.path)
        self.f = open(self.path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(COLUMNS)
        self.n, self.flush_every = 0, flush_every

    def write(self, ts_recv, ltp, ev, ts_exch=""):
        row = [f"{ts_recv:.6f}", ltp]
        for i in range(LEVELS):
            row += [ev[i, 0], int(ev[i, 1]), ev[i, 2], int(ev[i, 3])]
        self.w.writerow(row + [ts_exch])
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def close(self):
        self.f.flush()
        self.f.close()


class TickHandler:
    """Turns Kite ticks into recorded events and (optionally) live predictions.
    Pure Python / no network: testable with fake ticks and a fake clock."""

    def __init__(self, token_to_symbol, rec_dir, scorer=None, pred_dir=None, now_fn=time.time,
                 all_hours=False, report_every=2000):
        self.sym = token_to_symbol
        self.rec_dir, self.scorer, self.pred_dir = rec_dir, scorer, pred_dir
        self.now, self.all_hours = now_fn, all_hours
        self.last = {}
        self.writers, self.pred_writers = {}, {}
        self.counts = {s: 0 for s in token_to_symbol.values()}
        self.report_every, self.total = report_every, 0

    def _writer(self, store, d, symbol, day, header=None):
        key = (symbol, day)
        if key not in store:
            if header is None:
                store[key] = RecordingWriter(d, symbol, day)
            else:
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, f"{symbol}_{day}.csv")
                new = not os.path.exists(p)
                f = open(p, "a", buffering=1)
                if new:
                    f.write(",".join(header) + "\n")
                store[key] = f
        return store[key]

    def on_ticks(self, ticks):
        now = self.now()
        if not self.all_hours and not in_session(now):
            return
        day = ist_date(now)
        for tk in ticks:
            symbol = self.sym.get(tk.get("instrument_token"))
            ev = tick_to_event(tk)
            if symbol is None or ev is None:
                continue
            if not (ev[0, 0] > 0 and ev[0, 2] > 0 and ev[0, 0] >= ev[0, 2]):
                continue                                   # empty or crossed best quotes
            prev = self.last.get(symbol)
            if prev is not None and np.array_equal(prev, ev):
                continue                                   # no depth change: not an event
            self.last[symbol] = ev
            ts_exch = tk.get("exchange_timestamp")
            self._writer(self.writers, self.rec_dir, symbol, day).write(
                now, tk.get("last_price", ""), ev, ts_exch.isoformat() if ts_exch else "")
            self.counts[symbol] += 1
            self.total += 1
            if self.scorer is not None:
                mid, probs = self.scorer.push(symbol, ev)
                if mid is not None:
                    p = ["", "", ""] if probs is None else [f"{x:.6f}" for x in probs]
                    f = self._writer(self.pred_writers, self.pred_dir, symbol, day,
                                     header=["ts_recv", "symbol", "mid", "p_up", "p_stat", "p_down"])
                    f.write(",".join([f"{now:.6f}", symbol, f"{mid:.6f}"] + p) + "\n")
            if self.total % self.report_every == 0:
                print(f"[collector] {self.total} events  " +
                      " ".join(f"{s}:{c}" for s, c in sorted(self.counts.items())), flush=True)

    def close(self):
        for w in self.writers.values():
            w.close()
        for f in self.pred_writers.values():
            f.close()
