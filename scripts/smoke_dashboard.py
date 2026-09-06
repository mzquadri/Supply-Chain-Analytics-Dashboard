"""Start the dashboard and fire every callback over HTTP.

    python scripts/smoke_dashboard.py --data data/sample_order_book.csv

The original defect in this repository was that the application registered no
callbacks. Nothing an import check or a unit test on the figure builders would
have caught: the app started, the pages loaded and the charts drew. Only the
filters did nothing.

So this runs the real server and posts to `_dash-update-component` the way the
browser does, for every callback and several filter combinations, including one
that matches no orders. A callback that raises returns HTTP 500 and fails the
build.

It also checks that the filters change the answer, and that splitting revenue
by market adds back up to the unfiltered total.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILTER_COMBINATIONS = [
    ("All", "All", "the whole book"),
    ("Europe", "All", "one market"),
    ("All", "Same Day", "one shipping mode"),
    ("Europe", "Same Day", "both together"),
]


def post(base: str, output: str, outputs: list[dict], start: str, end: str,
         market: str, mode: str) -> dict:
    payload = {
        "output": output,
        "outputs": outputs,
        "inputs": [
            {"id": "date-range", "property": "start_date", "value": start},
            {"id": "date-range", "property": "end_date", "value": end},
            {"id": "market-filter", "property": "value", "value": market},
            {"id": "shipping-filter", "property": "value", "value": mode},
        ],
        "changedPropIds": ["market-filter.value"],
    }
    request = urllib.request.Request(
        f"{base}/_dash-update-component", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["response"]


def wait_for(base: str, attempts: int = 60) -> None:
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(f"{base}/", timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:  # the server is simply not up yet
            time.sleep(1)
    raise SystemExit("  the dashboard did not start")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "sample_order_book.csv")
    parser.add_argument("--port", type=int, default=8099)
    arguments = parser.parse_args()

    from src import kpi_engine as engine
    from src.dashboard import create_dash_app

    app = create_dash_app(arguments.data)
    if not app.callback_map:
        raise SystemExit("  the app registers no callbacks; every filter is inert")

    frame = engine.load(arguments.data)
    first = frame[engine.ORDER_DATE].min().date()
    last = frame[engine.ORDER_DATE].max().date()

    base = f"http://127.0.0.1:{arguments.port}"
    server = threading.Thread(
        target=lambda: app.run(port=arguments.port, debug=False,
                               use_reloader=False),
        daemon=True)
    server.start()
    wait_for(base)
    print(f"  serving on {base}")

    # Each callback's key encodes its outputs as "..id.prop...id.prop..".
    fired = 0
    for key in sorted(app.callback_map):
        outputs = []
        for item in key.strip(".").split("..."):
            identifier, _, prop = item.rpartition(".")
            outputs.append({"id": identifier, "property": prop})
        names = [entry["id"] for entry in outputs]

        for market, mode, label in FILTER_COMBINATIONS:
            try:
                result = post(base, key, outputs, str(first), str(last),
                              market, mode)
            except urllib.error.HTTPError as error:
                raise SystemExit(
                    f"  {', '.join(names)} failed on {label}: "
                    f"HTTP {error.code}") from error
            missing = [name for name in names if name not in result]
            if missing:
                raise SystemExit(f"  {', '.join(names)} returned nothing for "
                                 f"{', '.join(missing)} on {label}")
            fired += 1

        # A selection matching no orders must render, not raise.
        try:
            post(base, key, outputs, "2099-01-01", "2099-12-31", "All", "All")
        except urllib.error.HTTPError as error:
            raise SystemExit(f"  {', '.join(names)} failed on an empty "
                             f"selection: HTTP {error.code}") from error
        fired += 1
        print(f"  ok  {', '.join(names)}")

    print(f"  {len(app.callback_map)} callbacks, {fired} invocations, no errors")

    # The filters must change the answer, and the split must reconcile.
    total = float(frame["Sales"].sum())
    parts = sum(float(engine.apply_filters(frame, market=market)["Sales"].sum())
                for market in frame["Market"].dropna().unique())
    if abs(parts - total) > 0.01:
        raise SystemExit(f"  the market split does not reconcile: "
                         f"{parts:,.2f} against {total:,.2f}")
    print(f"  the market split reconciles to the unfiltered total "
          f"(${total:,.2f})")

    narrowed = engine.apply_filters(frame, market="Europe")
    if not 0 < len(narrowed) < len(frame):
        raise SystemExit("  a market filter did not narrow the selection")
    print("  filters narrow the selection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
