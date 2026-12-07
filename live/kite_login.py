"""
Daily Kite Connect login (access tokens expire every day, and Kite has no headless login).

  export KITE_API_KEY=...            # from developers.kite.trade (paid "Connect" plan needed for live data)
  python -m live.kite_login          # opens the login URL; paste the request_token from the redirect URL

The API secret is read with getpass (not echoed, not stored). Only the access token is saved, with
permissions 600, to ~/.kite_access_token.json. Nothing here can place orders; this project only reads data.
"""
import getpass
import json
import os
import sys
import time

from .ticks import ist_date

TOKEN_FILE = os.path.expanduser("~/.kite_access_token.json")


def load_access_token():
    try:
        d = json.load(open(TOKEN_FILE))
    except FileNotFoundError:
        raise SystemExit("No access token: run `python -m live.kite_login` first (needed once per day).")
    if d.get("date") != ist_date(time.time()):
        raise SystemExit("Saved Kite access token is from a previous day: run `python -m live.kite_login`.")
    return d["access_token"]


def main():
    from kiteconnect import KiteConnect
    api_key = os.environ.get("KITE_API_KEY") or input("KITE_API_KEY: ").strip()
    kite = KiteConnect(api_key=api_key)
    print("1) Open this URL, log in, and approve:\n  ", kite.login_url())
    print("2) You'll be redirected to your app's redirect URL; copy the `request_token=...` value from it.")
    rt = input("request_token: ").strip()
    secret = os.environ.get("KITE_API_SECRET") or getpass.getpass("API secret (hidden): ").strip()
    sess = kite.generate_session(rt, api_secret=secret)
    with open(TOKEN_FILE, "w") as f:
        json.dump({"date": ist_date(time.time()), "access_token": sess["access_token"]}, f)
    os.chmod(TOKEN_FILE, 0o600)
    print("Saved access token for today ->", TOKEN_FILE)


if __name__ == "__main__":
    sys.exit(main())
