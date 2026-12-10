"""Coletor experimental IEX: um ativo, sem modelos e sem ordens.

Instalar: python -m pip install -r requirements.txt
          python -m pip install pymongo "websockets>=14,<17" tzdata
Executar: python coletar_alpaca_iex_intraday.py --symbol CAPR --db NOME_DB_LOCAL
"""
import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import requests
from dotenv import load_dotenv
from pymongo import MongoClient
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

UTC = timezone.utc
NY = ZoneInfo("America/New_York")
ONE = timedelta(minutes=1)
FIVE = timedelta(minutes=5)
WS = "wss://stream.data.alpaca.markets/v2/iex"
REST = "https://data.alpaca.markets/v2/stocks"
LOG = logging.getLogger("iex_probe")


def now():
    return datetime.now(UTC)


def parse_ts(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def bucket(t):
    return t.replace(minute=t.minute // 5 * 5, second=0, microsecond=0)


def key(symbol, minutes, t):
    return f"iex:{symbol}:{minutes}m:{t.isoformat()}"


def aggregate(rows, start, end):
    """Nunca inventa candles. Volume soma somente minutos observados."""
    rows = sorted(rows, key=lambda r: r["timestamp"])
    expected = [start + i * ONE for i in range(int((end - start) / ONE))]
    observed = {r["timestamp"] for r in rows}
    missing = [t for t in expected if t not in observed]
    result = {
        "minutes_expected": len(expected),
        "minutes_observed": len(observed),
        "missing_minutes": missing,
        "status": "complete" if not missing else ("partial" if rows else "empty"),
        "transports": sorted({r["transport"] for r in rows}),
    }
    if rows:
        result.update(open=rows[0]["open"], high=max(r["high"] for r in rows),
                      low=min(r["low"] for r in rows), close=rows[-1]["close"],
                      volume=sum(r["volume"] for r in rows))
    return result


class Collector:
    def __init__(self, args, api_key, secret, db):
        self.args = args
        self.symbol = args.symbol
        self.bars = db[args.collection]
        self.events = db[args.collection + "_events"]
        self.headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret}
        self.auth = {"action": "auth", "key": api_key, "secret": secret}
        self.http = requests.Session()
        self.http.headers.update(self.headers)
        self.calendar = xcals.get_calendar("XNYS")

    def event(self, kind, **fields):
        self.events.insert_one({"symbol": self.symbol, "feed": "iex",
                                "kind": kind, "recorded_at": now(), **fields})

    def save_minute(self, bar, transport, received=None):
        t = parse_ts(bar["t"])
        doc = {"symbol": self.symbol, "feed": "iex", "timeframe": "1m",
               "timestamp": t, "end_at": t + ONE, "session": t.astimezone(NY).date().isoformat(),
               "open": bar["o"], "high": bar["h"], "low": bar["l"],
               "close": bar["c"], "volume": bar["v"],
               "transport": transport, "adjustment": "raw", "stored_at": now()}
        ident = key(self.symbol, 1, t)
        if transport == "rest":
            self.bars.update_one({"_id": ident}, {"$setOnInsert": doc}, upsert=True)
        else:
            updates = {"$set": {**doc, "last_ws_received_at": received}}
            if transport == "ws_bar":
                updates["$min"] = {"first_ws_received_at": received}
            # Updated bars replace the full previous OHLCV, never add its volume.
            self.bars.update_one({"_id": ident}, updates, upsert=True)
            latency = (received - (t + ONE)).total_seconds()
            self.event(transport, timestamp=t, candle_end=t + ONE,
                       received_at=received, latency_seconds=latency,
                       o=bar["o"], h=bar["h"], l=bar["l"], c=bar["c"], v=bar["v"])
            LOG.info("%s %s 1m O=%s H=%s L=%s C=%s V=%s latency=%.3fs",
                     transport, t.astimezone(NY), bar["o"], bar["h"], bar["l"],
                     bar["c"], bar["v"], latency)

    def save_five(self, start, session_end, reason, log=False):
        end = min(start + FIVE, session_end)
        if end <= start or now() < end:
            return
        rows = list(self.bars.find({"symbol": self.symbol, "feed": "iex",
                                    "timeframe": "1m",
                                    "timestamp": {"$gte": start, "$lt": end}}))
        result = aggregate(rows, start, end)
        ident = key(self.symbol, 5, start)
        old = self.bars.find_one({"_id": ident})
        payload = {"symbol": self.symbol, "feed": "iex", "timeframe": "5m",
                   "timestamp": start, "end_at": end, "session": start.astimezone(NY).date().isoformat(),
                   "adjustment": "raw", **result}
        changed = old is None or any(old.get(k) != v for k, v in payload.items())
        live_complete = (result["status"] == "complete"
                         and all(r.get("first_ws_received_at") is not None for r in rows))
        first_live = live_complete and reason.startswith("ws") and (
            old is None or "first_complete_ws_aggregated_at" not in old)
        if not changed and not first_live:
            return
        published = now()
        updates = {"$set": {**payload, "last_aggregated_at": published, "last_reason": reason},
                   "$setOnInsert": {"first_aggregated_at": published}}
        if result["status"] == "empty":
            updates["$unset"] = dict.fromkeys(("open", "high", "low", "close", "volume"), "")
        # Measure live publication only when every expected minute came by WS.
        if first_live:
            updates["$min"] = {"first_complete_ws_aggregated_at": published,
                               "first_complete_ws_latency_seconds": (published - end).total_seconds()}
        self.bars.update_one({"_id": ident}, updates, upsert=True)
        if log:
            LOG.info("5m %s %s %d/%d C=%s reason=%s",
                     start.astimezone(NY), result["status"], result["minutes_observed"],
                     result["minutes_expected"], result.get("close"), reason)
            self.event("aggregate_5m", timestamp=start, candle_end=end, reason=reason,
                       status=result["status"], minutes_observed=result["minutes_observed"],
                       minutes_expected=result["minutes_expected"], published_at=published,
                       latency_seconds=(published - end).total_seconds())

    def bounds(self, session):
        return (self.calendar.session_open(session).to_pydatetime().astimezone(UTC),
                self.calendar.session_close(session).to_pydatetime().astimezone(UTC))

    def backfill(self, start, session_end):
        # REST only inserts missing 1m bars. Never erases WS timing or revisions.
        cutoff = min(now().replace(second=0, microsecond=0), session_end)
        if cutoff <= start:
            return
        params = {"timeframe": "1Min", "feed": "iex", "adjustment": "raw",
                  "start": start.isoformat(), "end": cutoff.isoformat(),
                  "limit": 10000, "sort": "asc"}
        count = 0
        while True:
            response = self.http.get(f"{REST}/{self.symbol}/bars", params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            for bar in data.get("bars") or []:
                if start <= parse_ts(bar["t"]) < cutoff:
                    self.save_minute(bar, "rest")
                    count += 1
            token = data.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        t = start
        while min(t + FIVE, session_end) <= cutoff and t < session_end:
            self.save_five(t, session_end, "rest_backfill")
            t += FIVE
        LOG.info("REST %s returned %d minute bars", start.astimezone(NY).date(), count)
        self.event("rest_backfill", start=start, cutoff=cutoff, bars_returned=count)

    def try_backfill(self, start, end):
        try:
            self.backfill(start, end)
        except requests.RequestException as exc:
            LOG.warning("REST backfill failed (%s); WS can still be tested", type(exc).__name__)
            self.event("rest_backfill_failed", start=start, detail=type(exc).__name__,
                       http_status=exc.response.status_code if exc.response is not None else None)
            if self.args.backfill_only:
                raise

    def receive(self, socket, timeout=15):
        raw = socket.recv(timeout=timeout)
        received = now()
        messages = json.loads(raw)
        if not isinstance(messages, list):
            raise RuntimeError("Unexpected WebSocket message")
        for message in messages:
            if message.get("T") == "error":
                code = message.get("code")
                if code in (401, 402, 403, 405, 406, 409):
                    raise PermissionError(f"Alpaca WS error {code}: {message.get('msg')}")
                raise RuntimeError(f"Alpaca WS error {code}: {message.get('msg')}")
        return messages, received

    def stream(self, start, end):
        deadline = end + timedelta(seconds=45)
        if self.args.duration_minutes:
            deadline = min(deadline, now() + timedelta(minutes=self.args.duration_minutes))
        next_bucket = max(start, bucket(now()))
        retries = 0

        def flush():
            nonlocal next_bucket
            while next_bucket < end and now() >= min(next_bucket + FIVE, end):
                self.save_five(next_bucket, end, "ws_clock", log=True)
                next_bucket += FIVE

        while now() < deadline:
            try:
                with connect(WS, open_timeout=10, close_timeout=2,
                             ping_interval=20, ping_timeout=20) as socket:
                    greeting, _ = self.receive(socket)
                    if not any(m.get("msg") == "connected" for m in greeting):
                        raise RuntimeError("Missing connection acknowledgement")
                    socket.send(json.dumps(self.auth))
                    ack, _ = self.receive(socket)
                    if not any(m.get("msg") == "authenticated" for m in ack):
                        raise PermissionError("Authentication not confirmed")
                    socket.send(json.dumps({"action": "subscribe", "bars": [self.symbol],
                                            "updatedBars": [self.symbol]}))
                    ack, _ = self.receive(socket)
                    if not any(m.get("T") == "subscription"
                               and self.symbol in m.get("bars", [])
                               and self.symbol in m.get("updatedBars", []) for m in ack):
                        raise RuntimeError("Subscription not confirmed")
                    self.event("ws_connected")
                    LOG.info("IEX streaming %s; session ends %s", self.symbol, end.astimezone(NY))
                    retries = 0
                    while now() < deadline:
                        try:
                            messages, received = self.receive(socket, timeout=1)
                        except TimeoutError:
                            flush()
                            continue
                        for message in messages:
                            kind = message.get("T")
                            if kind not in ("b", "u") or message.get("S") != self.symbol:
                                continue
                            t = parse_ts(message["t"])
                            if not start <= t < end:
                                continue
                            transport = "ws_bar" if kind == "b" else "ws_update"
                            self.save_minute(message, transport, received)
                            self.save_five(bucket(t), end, transport, log=True)
                        flush()
            except PermissionError:
                raise
            except (OSError, RuntimeError, TimeoutError, WebSocketException) as exc:
                retries += 1
                self.event("ws_disconnect", detail=type(exc).__name__)
                LOG.warning("WS disconnected (%s); reconnecting", type(exc).__name__)
                flush()
                time.sleep(min(2 ** min(retries, 5), 30, max(0, (deadline - now()).total_seconds())))
        flush()

    def run(self):
        day = self.args.date or now().astimezone(NY).date().isoformat()
        session = self.calendar.date_to_session(day, direction="none")
        start, end = self.bounds(session)
        if not self.args.backfill_only:
            if day != now().astimezone(NY).date().isoformat() or now() >= end:
                raise SystemExit("Pregao encerrado ou data passada: use --backfill-only.")
        previous = session
        history = []
        for _ in range(self.args.history_sessions):
            previous = self.calendar.previous_session(previous)
            history.append(previous)
        for old in reversed(history):
            self.try_backfill(*self.bounds(old))
        self.try_backfill(start, end)
        if self.args.backfill_only:
            return
        try:
            self.stream(start, end)
        except KeyboardInterrupt:
            LOG.info("Interrompido pelo usuario. Dados ja persistidos.")
            return
        # Reconcile after the live measurement, not during it.
        self.try_backfill(start, end)
        LOG.info("Coleta encerrada. Consulte os eventos de reconciliacao REST.")



def compare_session(collector, db):
    """Snapshot independente por execução, sem modificar os dados do streaming."""
    import math
    from uuid import uuid4

    args = collector.args
    symbol = args.symbol
    day = args.date or now().astimezone(NY).date().isoformat()
    session = collector.calendar.date_to_session(day, direction="none")
    start, end = collector.bounds(session)
    if now() < end + timedelta(minutes=16):
        raise SystemExit("Comparacao historica: execute apos 16 minutos do encerramento.")
    target = db[args.collection + "_comparison"]
    run_id = uuid4().hex
    total_minutes = int((end - start) / ONE)
    total_five = (total_minutes + 4) // 5
    summary = {"run_id": run_id, "symbol": symbol, "session": day,
               "expected_1m": total_minutes, "expected_5m": total_five,
               "series": {}, "comparisons": {}}
    series = {}

    def normalized(t, o, h, l, c, v, minutes, feed, method):
        if t.tzinfo is None:
            raise ValueError("Timestamp sem timezone")
        t = t.astimezone(UTC)
        if not start <= t < end:
            return None
        vals = [float(x) for x in (o, h, l, c, v)]
        if not all(math.isfinite(x) for x in vals):
            return None
        o, h, l, c, v = vals
        if l > min(o, c) or h < max(o, c) or v < 0:
            raise ValueError("OHLCV inconsistente")
        return {"timestamp": t, "end_at": min(t + minutes * ONE, end),
                "open": o, "high": h, "low": l, "close": c, "volume": int(v),
                "transport": "historical", "symbol": symbol, "session": day,
                "feed": feed, "method": method, "timeframe": f"{minutes}m"}

    def alpaca_rows(feed, minutes):
        params = {"timeframe": f"{minutes}Min", "feed": feed, "adjustment": "raw",
                  "start": start.isoformat(), "end": end.isoformat(),
                  "limit": 10000, "sort": "asc"}
        rows = []
        while True:
            response = collector.http.get(f"{REST}/{symbol}/bars", params=params, timeout=20)
            response.raise_for_status()
            data = response.json()
            for b in data.get("bars") or []:
                row = normalized(parse_ts(b["t"]), b["o"], b["h"], b["l"], b["c"],
                                 b["v"], minutes, feed, "native")
                if row is not None:
                    rows.append(row)
            token = data.get("next_page_token")
            if not token:
                return rows
            params["page_token"] = token

    def yahoo_rows(minutes):
        import yfinance as yf
        # Keep Yahoo adjustment policy explicit. auto_adjust=False does not
        # guarantee historical split-unadjusted prices.
        frame = yf.Ticker(symbol).history(
            start=start.astimezone(NY), end=end.astimezone(NY),
            interval=f"{minutes}m", prepost=False, actions=False,
            auto_adjust=False, back_adjust=False, repair=False,
            rounding=False, timeout=20, raise_errors=True)
        rows = []
        for ts, b in frame.iterrows():
            row = normalized(ts.to_pydatetime(), b["Open"], b["High"], b["Low"],
                             b["Close"], b["Volume"], minutes, "yahoo", "native")
            if row is not None:
                rows.append(row)
        return rows

    def persist(feed, method, minutes, rows):
        name = f"{feed}_{method}_{minutes}m"
        distinct = {}
        for row in rows:
            t = row["timestamp"]
            if t in distinct:
                raise ValueError(f"Duplicate timestamp in {name}: {t}")
            distinct[t] = row
        docs = [{"run_id": run_id, "kind": "bar", **row,
                 "adjustment": "raw" if feed != "yahoo" else "auto_adjust_false"}
                for row in distinct.values()]
        if docs:
            target.insert_many(docs)
        usable = {t: row for t, row in distinct.items() if "close" in row}
        series[name] = usable
        expected = total_minutes if minutes == 1 else total_five
        summary["series"][name] = {
            "status": "ok" if usable else "empty",
            "intervals": len(distinct), "available": len(usable),
            "coverage_pct": round(100 * len(usable) / expected, 4),
            "volume": sum(r["volume"] for r in usable.values()),
            "high": max((r["high"] for r in usable.values()), default=None),
            "low": min((r["low"] for r in usable.values()), default=None)}
        if method == "aggregated":
            summary["series"][name]["completeness"] = {
                status: sum(r.get("status") == status for r in distinct.values())
                for status in ("complete", "partial", "empty")}

    for feed in ("iex", "sip", "yahoo"):
        for minutes in (1, 5):
            name = f"{feed}_native_{minutes}m"
            try:
                rows = yahoo_rows(minutes) if feed == "yahoo" else alpaca_rows(feed, minutes)
            except Exception as exc:
                error = {"status": "error", "error_type": type(exc).__name__}
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    error["http_status"] = exc.response.status_code
                summary["series"][name] = error
                LOG.warning("%s failed: %s", name, error)
                continue
            persist(feed, "native", minutes, rows)
            LOG.info("%s: %s", name, summary["series"][name])
            if minutes == 1:
                grouped = {}
                for row in rows:
                    grouped.setdefault(bucket(row["timestamp"]), []).append(row)
                aggregated = []
                t = start
                while t < end:
                    stop = min(t + FIVE, end)
                    aggregated.append({
                        "symbol": symbol, "session": day, "feed": feed,
                        "method": "aggregated", "timeframe": "5m",
                        "timestamp": t, "end_at": stop,
                        **aggregate(grouped.get(t, []), t, stop)})
                    t += FIVE
                persist(feed, "aggregated", 5, aggregated)

    def differences(left, right):
        if left not in series or right not in series:
            return {"status": "unavailable"}
        a, b = series[left], series[right]
        common = sorted(a.keys() & b.keys())
        result = {"matched": len(common), "only_left": len(a.keys() - b.keys()),
                  "only_right": len(b.keys() - a.keys())}
        for field in ("open", "high", "low", "close"):
            delta = [abs(a[t][field] - b[t][field]) for t in common]
            relative = [100 * abs(a[t][field] - b[t][field]) / abs(b[t][field])
                        for t in common if b[t][field] != 0]
            result[field] = {"mae_usd": sum(delta) / len(delta) if delta else None,
                             "max_abs_usd": max(delta, default=None),
                             "mean_abs_pct": sum(relative) / len(relative) if relative else None}
        result["volume_left"] = sum(a[t]["volume"] for t in common)
        result["volume_right"] = sum(b[t]["volume"] for t in common)
        return result

    for feed in ("iex", "sip", "yahoo"):
        left, right = f"{feed}_aggregated_5m", f"{feed}_native_5m"
        summary["comparisons"][f"{left}_vs_{right}"] = differences(left, right)
    for left in ("iex_aggregated_5m", "iex_native_5m", "yahoo_native_5m",
                 "yahoo_aggregated_5m", "sip_aggregated_5m"):
        summary["comparisons"][f"{left}_vs_sip_native_5m"] = differences(left, "sip_native_5m")
    # MongoDB adds _id only to the outer document, not to summary.
    target.insert_one({"kind": "summary", "recorded_at": now(), **summary})
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    LOG.info("Comparison saved in %s; run_id=%s", target.full_name, run_id)



def latency_stats(values):
    import math
    import statistics
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": values[math.ceil(.95 * len(values)) - 1],
            "max": values[-1], "min": values[0]}


def write_live_report(args, db, run_id=None):
    """Read-only point-in-time export, including active runs; no provider calls."""
    from uuid import uuid4
    target = db[args.collection + "_live"]
    cutoff = now()
    query = {"kind": "run", "symbol": args.symbol, "recorded_at": {"$lte": cutoff}}
    if run_id:
        query["run_id"] = run_id
    run = target.find_one(query, sort=[("recorded_at", -1)])
    if not run:
        raise ValueError("Nenhuma coleta live encontrada.")
    rid = run["run_id"]
    ended = target.find_one({"run_id": rid, "kind": "run_end", "recorded_at": {"$lte": cutoff}})
    start, end = run["eligible_start"], run["session_end"]
    stopped = min(cutoff, run["deadline"], ended["stopped_at"] if ended else cutoff)
    fields = ("open", "high", "low", "close", "volume")
    allowed = ("kind", "source", "timeframe", "timestamp", "candle_end",
               "observed_at", "recorded_at", "observation", "latency_seconds",
               "minutes_observed", "minutes_expected", "event_type", "requested_at",
               "request_seconds", "closed_bars", "newest_closed_bar", "error_type",
               *fields)
    rows = [{k: row[k] for k in allowed if k in row}
            for row in target.find({"run_id": rid, "recorded_at": {"$lte": cutoff},
                "kind": {"$in": ["candle", "poll", "poll_error", "connected", "disconnect", "error"]}},
                {"_id": 0, **{k: 1 for k in allowed}}).sort([("recorded_at", 1), ("_id", 1)])]
    result = {"schema": "iex_live_report_v1", "run_id": rid, "symbol": run["symbol"],
              "session": run["session"], "status": "final" if ended else "partial",
              "generated_at_utc": cutoff, "eligible_start": start, "session_end": end,
              "observation_cutoff": stopped, "deadline": run["deadline"],
              "worker_errors": ended.get("worker_errors", []) if ended else None,
              "methodology": {"latency": "observed_at minus candle_end; seconds",
                              "coverage": "elapsed eligible closed intervals only; recent bars may still arrive",
                              "price_comparison": "IEX versus Yahoo, neither is ground truth; SIP comparison separate",
                              "observations": "first and changed values, not all repeated polls"},
              "sources": {}, "matched_5m": [], "observations": rows}
    groups = {}
    for source, timeframe, step in (("iex_ws", "1m", ONE), ("iex_ws", "5m", FIVE),
                                    ("yahoo_rest", "5m", FIVE)):
        expected = set()
        t = start
        while t < end and min(t + step, end) <= stopped:
            expected.add(t)
            t += step
        grouped = {}
        for row in rows:
            if (row["kind"] == "candle" and row["source"] == source and
                    row.get("timeframe") == timeframe and row.get("timestamp") in expected and
                    row.get("observed_at", cutoff) <= stopped):
                grouped.setdefault(row["timestamp"], []).append(row)
        for observations in grouped.values():
            observations.sort(key=lambda x: (x["observed_at"], x["recorded_at"]))
        groups[(source, timeframe)] = grouped
        stats = {"expected": len(expected), "available": len(grouped),
                 "missing": sorted(expected - grouped.keys()),
                 "coverage_pct": 100 * len(grouped) / len(expected) if expected else None,
                 "first_latency_seconds": latency_stats([v[0]["latency_seconds"] for v in grouped.values()]),
                 "last_observed_change_seconds": latency_stats([v[-1]["latency_seconds"] for v in grouped.values()]),
                 "candles_revised": sum(len(v) > 1 for v in grouped.values()),
                 "revision_events": sum(len(v)-1 for v in grouped.values())}
        if source == "iex_ws" and timeframe == "5m":
            stats["complete_5m"] = sum(v[-1].get("minutes_observed") == v[-1].get("minutes_expected") == 5
                                      for v in grouped.values())
            stats["partial_5m"] = len(grouped) - stats["complete_5m"]
        result["sources"].setdefault(source, {})[timeframe] = stats
    for source in ("iex_ws", "yahoo_rest"):
        events = [r for r in rows if r["source"] == source]
        result["sources"][source]["events"] = {k: sum(r["kind"] == k for r in events)
            for k in ("connected", "disconnect", "error", "poll", "poll_error")}
    left, right = groups[("iex_ws", "5m")], groups[("yahoo_rest", "5m")]
    for t in sorted(left.keys() & right.keys()):
        a, b = left[t][-1], right[t][-1]
        result["matched_5m"].append({"timestamp": t,
            "iex_first_latency_seconds": left[t][0]["latency_seconds"],
            "yahoo_first_latency_seconds": right[t][0]["latency_seconds"],
            "iex_minutes_observed": a.get("minutes_observed"),
            "iex_latest": {k: a[k] for k in fields}, "yahoo_latest": {k: b[k] for k in fields},
            "iex_minus_yahoo": {k: a[k]-b[k] for k in fields},
            "close_difference_pct": 100*(a["close"]/b["close"]-1) if b["close"] else None})
    result["matched_count"] = len(result["matched_5m"])
    # Atomic replacement: an upload never sees a half-written JSON file.
    folder = Path(args.report_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not rid or not all(c.isalnum() or c in "-_" for c in rid):
        raise ValueError("Invalid run_id for report filename")
    dest = folder / f"{run['symbol']}_{run['session']}_{rid}_{result['status']}.json"
    temp = folder / f".{dest.name}.{uuid4().hex}.tmp"
    try:
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                   default=lambda x: x.isoformat() if isinstance(x, datetime) else str(x)),
                        encoding="utf-8")
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    LOG.info("REPORT %s | matched=%d | %s", result["status"], result["matched_count"], dest)
    return dest


def live_compare(collector, db):
    """Concurrent single-symbol probe; no REST backfill contaminates WS timing."""
    import math
    import threading
    from uuid import uuid4

    import yfinance as yf

    args = collector.args
    day = now().astimezone(NY).date().isoformat()
    if args.date and args.date != day:
        raise SystemExit("--live-compare exige a data atual de Nova York")
    session = collector.calendar.date_to_session(day, direction="none")
    start, end = collector.bounds(session)
    if now() >= end:
        raise SystemExit("Pregao encerrado. Execute --live-compare durante o proximo pregao.")
    target = db[args.collection + "_live"]
    run_id = uuid4().hex
    started = now()
    # Exclude the first partial bucket if the experiment starts mid-candle.
    first = max(start, bucket(started))
    if first < started and first != start:
        first += FIVE
    elif first == start and started > start:
        first += FIVE
    deadline = end + timedelta(seconds=60)
    if args.duration_minutes:
        deadline = min(deadline, started + timedelta(minutes=args.duration_minutes))
    stop = threading.Event()
    errors = []
    fields = ("open", "high", "low", "close", "volume")
    diagnostic_lock = threading.Lock()
    counts = {key: {"first": 0, "revision": 0} for key in
              (("iex_ws", "1m"), ("iex_ws", "5m"), ("yahoo_rest", "5m"))}
    diagnostic = {"status": "connecting", "last_data": None, "polls": 0,
                  "poll_errors": 0, "disconnects": 0}

    def heartbeat():
        with diagnostic_lock:
            d = diagnostic.copy()
            c = {k: v.copy() for k, v in counts.items()}
        age = "n/a" if d["last_data"] is None else f"{time.monotonic()-d['last_data']:.1f}s"
        LOG.info("HEARTBEAT %s | IEX=%s last_data=%s disconnects=%d | "
                 "IEX 1m=%s 5m=%s | Yahoo 5m=%s polls=%d errors=%d",
                 collector.symbol, d["status"], age, d["disconnects"],
                 c[("iex_ws", "1m")], c[("iex_ws", "5m")], c[("yahoo_rest", "5m")],
                 d["polls"], d["poll_errors"])

    def record(kind, source, **extra):
        target.insert_one({"run_id": run_id, "kind": kind, "source": source,
                           "symbol": collector.symbol, "session": day,
                           "recorded_at": now(), **extra})

    record("run", "system", started_at=started, eligible_start=first,
           session_end=end, deadline=deadline, yahoo_poll_seconds=args.poll_seconds)
    LOG.info("LIVE run_id=%s; eligible from %s NY; until %s NY",
             run_id, first.astimezone(NY), deadline.astimezone(NY))
    LOG.info("LIVE %s | MongoDB=%s | Yahoo poll=%.1fs | reports=%.1fs | first eligible=%s NY",
             collector.symbol, target.full_name, args.poll_seconds, args.report_seconds, first.astimezone(NY))

    def active():
        return not stop.is_set() and now() < deadline

    def publish(source, timeframe, t, observed, values, state, **meta):
        # Record post-close observations only, preserving the first and all changes.
        candle_end = min(t + (ONE if timeframe == "1m" else FIVE), end)
        if t < first or t >= end or observed < candle_end or observed > deadline:
            return
        signature = tuple(values[k] for k in fields) + (meta.get("minutes_observed"),)
        previous = state.get(t)
        if previous == signature:
            return
        state[t] = signature
        record("candle", source, timeframe=timeframe, timestamp=t,
               candle_end=candle_end, observed_at=observed,
               latency_seconds=(observed - candle_end).total_seconds(),
               observation="first" if previous is None else "revision",
               **values, **meta)
        observation = "first" if previous is None else "revision"
        with diagnostic_lock:
            counts[(source, timeframe)][observation] += 1
        coverage = (f" coverage={meta['minutes_observed']}/{meta['minutes_expected']}"
                    if "minutes_observed" in meta else "")
        LOG.info("%s %s %s %s | O=%s H=%s L=%s C=%s V=%s | latency=%.3fs%s",
                 source, timeframe, t.astimezone(NY), observation,
                 *(values[k] for k in fields), (observed-candle_end).total_seconds(), coverage)

    def iex_worker():
        minute_rows, state_1m, state_5m = {}, {}, {}
        next_bucket = first
        retries = 0

        def publish_bucket(t, observed):
            if observed < min(t + FIVE, end):
                return
            rows = [minute_rows[t + i * ONE] for i in range(5)
                    if t + i * ONE in minute_rows and t + i * ONE < end]
            if not rows:
                return
            agg = aggregate(rows, t, min(t + FIVE, end))
            publish("iex_ws", "5m", t, observed,
                    {k: agg[k] for k in fields}, state_5m,
                    minutes_observed=agg["minutes_observed"],
                    minutes_expected=agg["minutes_expected"])

        def flush():
            nonlocal next_bucket
            observed = now()
            while next_bucket < end and observed >= min(next_bucket + FIVE, end):
                publish_bucket(next_bucket, observed)
                next_bucket += FIVE

        while active():
            try:
                with connect(WS, open_timeout=10, close_timeout=2,
                             ping_interval=20, ping_timeout=20) as socket:
                    greeting, _ = collector.receive(socket)
                    if not any(m.get("msg") == "connected" for m in greeting):
                        raise RuntimeError("Missing connection acknowledgement")
                    LOG.info("IEX WebSocket connected")
                    socket.send(json.dumps(collector.auth))
                    ack, _ = collector.receive(socket)
                    if not any(m.get("msg") == "authenticated" for m in ack):
                        raise PermissionError("Authentication not confirmed")
                    LOG.info("IEX authenticated")
                    socket.send(json.dumps({"action": "subscribe", "bars": [collector.symbol],
                                            "updatedBars": [collector.symbol]}))
                    ack, _ = collector.receive(socket)
                    if not any(m.get("T") == "subscription"
                               and collector.symbol in m.get("bars", [])
                               and collector.symbol in m.get("updatedBars", []) for m in ack):
                        raise RuntimeError("Subscription not confirmed")
                    record("connected", "iex_ws")
                    with diagnostic_lock:
                        diagnostic["status"] = "subscribed"
                    LOG.info("IEX subscribed | %s | bars + updatedBars", collector.symbol)
                    retries = 0
                    while active():
                        try:
                            messages, observed = collector.receive(socket, timeout=0.5)
                        except TimeoutError:
                            flush()
                            continue
                        if messages:
                            with diagnostic_lock:
                                diagnostic["last_data"] = time.monotonic()
                        for m in messages:
                            if m.get("T") not in ("b", "u") or m.get("S") != collector.symbol:
                                continue
                            t = parse_ts(m["t"])
                            if not first <= t < end or observed < t + ONE or observed > deadline:
                                continue
                            values = dict(zip(fields, (m["o"], m["h"], m["l"], m["c"], m["v"])))
                            minute_rows[t] = {"timestamp": t, "transport": "iex_ws", **values}
                            publish("iex_ws", "1m", t, observed, values, state_1m,
                                    event_type=m["T"])
                            publish_bucket(bucket(t), observed)
                        flush()
            except PermissionError as exc:
                record("error", "iex_ws", error_type=type(exc).__name__, detail=str(exc))
                errors.append("iex_ws authentication/subscription")
                with diagnostic_lock:
                    diagnostic["status"] = "auth_error"
                LOG.error("IEX authentication/subscription failed")
                return
            except (OSError, RuntimeError, TimeoutError, WebSocketException) as exc:
                retries += 1
                record("disconnect", "iex_ws", error_type=type(exc).__name__)
                with diagnostic_lock:
                    diagnostic["status"] = "reconnecting"
                    diagnostic["disconnects"] += 1
                LOG.warning("IEX disconnected: %s", type(exc).__name__)
                flush()
                stop.wait(min(30, 2 ** min(retries, 5)))
        flush()

    def yahoo_worker():
        ticker = yf.Ticker(collector.symbol)
        state = {}
        failures = 0
        while active():
            requested = now()
            try:
                # period=1d avoids a historical end time and its potential cache.
                frame = ticker.history(period="1d", interval="5m", prepost=False,
                                       actions=False, auto_adjust=False, back_adjust=False,
                                       repair=False, rounding=False, timeout=10,
                                       raise_errors=True)
                observed = now()
                count = 0
                newest = None
                for ts, bar in frame.iterrows():
                    t = ts.to_pydatetime()
                    if t.tzinfo is None:
                        raise ValueError("Yahoo timestamp without timezone")
                    t = t.astimezone(UTC)
                    if not start <= t < end or observed < min(t + FIVE, end):
                        continue
                    vals = [float(bar[k]) for k in ("Open", "High", "Low", "Close", "Volume")]
                    if not all(math.isfinite(v) for v in vals):
                        continue
                    vals[-1] = int(vals[-1])
                    count += 1
                    newest = t if newest is None else max(newest, t)
                    publish("yahoo_rest", "5m", t, observed, dict(zip(fields, vals)), state)
                record("poll", "yahoo_rest", requested_at=requested, observed_at=observed,
                       request_seconds=(observed - requested).total_seconds(),
                       closed_bars=count, newest_closed_bar=newest)
                with diagnostic_lock:
                    diagnostic["polls"] += 1
                LOG.info("Yahoo REST OK | %.3fs | closed=%d | newest=%s NY",
                         (observed-requested).total_seconds(), count,
                         newest.astimezone(NY) if newest else "n/a")
                failures = 0
            except Exception as exc:
                failures += 1
                record("poll_error", "yahoo_rest", requested_at=requested,
                       error_type=type(exc).__name__)
                with diagnostic_lock:
                    diagnostic["poll_errors"] += 1
                LOG.warning("Yahoo poll failed: %s", type(exc).__name__)
            # Backoff on failures, including rate limits; never parallelize polls.
            delay = args.poll_seconds if not failures else min(120, args.poll_seconds * 2 ** min(failures, 5))
            stop.wait(max(0, delay - (now() - requested).total_seconds()))

    def guarded(worker, source):
        try:
            worker()
        except Exception as exc:
            LOG.exception("%s worker stopped", source)
            errors.append(source)
            record("error", source, error_type=type(exc).__name__)

    threads = [threading.Thread(target=guarded, args=(worker, source), name=source)
               for worker, source in ((iex_worker, "iex_ws"), (yahoo_worker, "yahoo_rest"))]
    for thread in threads:
        thread.start()
    next_heartbeat = time.monotonic() + 30
    next_report = time.monotonic() + args.report_seconds
    def report_safely():
        try:
            write_live_report(args, db, run_id)
        except Exception as exc:
            LOG.warning("Report unavailable: %s", type(exc).__name__)
    try:
        while any(thread.is_alive() for thread in threads) and active():
            current = time.monotonic()
            if current >= next_heartbeat:
                heartbeat()
                next_heartbeat = current + 30
            if current >= next_report:
                report_safely()
                next_report = current + args.report_seconds
            stop.wait(0.5)
    except KeyboardInterrupt:
        LOG.info("Coleta interrompida pelo usuario.")
    finally:
        stopped = min(now(), deadline)
        stop.set()
        for thread in threads:
            thread.join()
    record("run_end", "system", stopped_at=stopped, worker_errors=errors)
    report_safely()
    audit_live(collector, db, run_id, historical=False)


def audit_live(collector, db, run_id, historical=True):
    """Compare live first/last observations with a saved post-session snapshot."""
    args = collector.args
    target = db[args.collection + "_live"]
    query = {"kind": "run", "symbol": collector.symbol}
    if run_id:
        query["run_id"] = run_id
    run = target.find_one(query, sort=[("recorded_at", -1)])
    if not run:
        raise SystemExit("Nenhuma coleta live encontrada.")
    rid = run["run_id"]
    ended = target.find_one({"run_id": rid, "kind": "run_end"})
    if not ended:
        raise SystemExit("Coleta sem encerramento registrado; auditoria final indisponivel.")
    start, end = run["eligible_start"], run["session_end"]
    stopped = min(ended["stopped_at"], run["deadline"])
    # Only count fully elapsed intervals; last interval may have limited observation time.
    expected = []
    t = start
    while t < end and min(t + FIVE, end) <= stopped:
        expected.append(t)
        t += FIVE
    expected_set = set(expected)
    result = {"run_id": rid, "session": run["session"], "symbol": run["symbol"],
              "expected_5m": len(expected), "worker_errors": ended.get("worker_errors", []),
              "sources": {}}
    reference = {}
    if historical:
        comp = db[args.collection + "_comparison"]
        snapshot = comp.find_one({"kind": "summary", "symbol": run["symbol"],
                                  "session": run["session"],
                                  "series.sip_native_5m.status": "ok"},
                                 sort=[("recorded_at", -1)])
        if snapshot:
            result["reference_run_id"] = snapshot["run_id"]
            reference = {r["timestamp"]: r for r in comp.find({
                "run_id": snapshot["run_id"], "kind": "bar", "feed": "sip",
                "method": "native", "timeframe": "5m"})}
        else:
            result["reference_status"] = "run --compare after market close first"

    for source in ("iex_ws", "yahoo_rest"):
        grouped = {}
        for r in target.find({"run_id": rid, "source": source, "kind": "candle",
                              "timeframe": "5m"}).sort("observed_at", 1):
            if r["timestamp"] in expected_set:
                grouped.setdefault(r["timestamp"], []).append(r)
        firsts = [rows[0]["latency_seconds"] for rows in grouped.values()]
        lasts = [rows[-1]["latency_seconds"] for rows in grouped.values()]
        s = {"available_5m": len(grouped), "missing_5m": len(expected_set - grouped.keys()),
             "coverage_pct": 100 * len(grouped) / len(expected) if expected else None,
             "first_latency_seconds": latency_stats(firsts),
             "last_observed_change_seconds": latency_stats(lasts),
             "candles_revised": sum(len(rows) > 1 for rows in grouped.values()),
             "revision_events": sum(len(rows) - 1 for rows in grouped.values()),
             "polls": target.count_documents({"run_id": rid, "source": source, "kind": "poll"}),
             "poll_errors": target.count_documents({"run_id": rid, "source": source, "kind": "poll_error"}),
             "disconnects": target.count_documents({"run_id": rid, "source": source, "kind": "disconnect"})}
        if reference:
            common = sorted(grouped.keys() & reference.keys())
            s["sip_matched"] = len(common)
            for label, index in (("first_vs_sip", 0), ("last_vs_sip", -1)):
                s[label] = {}
                for field in ("open", "high", "low", "close"):
                    deltas = [abs(grouped[t][index][field] - reference[t][field]) for t in common]
                    s[label][field] = {"mae_usd": sum(deltas) / len(deltas) if deltas else None,
                                       "max_abs_usd": max(deltas, default=None)}
        result["sources"][source] = s
    target.insert_one({"kind": "audit", "recorded_at": now(), **result})
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="Um unico ativo do Rotation")
    parser.add_argument("--db", required=True, help="Nome do banco MongoDB local existente")
    parser.add_argument("--mongo-uri", default="mongodb://127.0.0.1:27017/")
    parser.add_argument("--collection", default="alpaca_iex_probe_bars")
    parser.add_argument("--history-sessions", type=int, default=5)
    parser.add_argument("--duration-minutes", type=float)
    parser.add_argument("--date", help="YYYY-MM-DD, para backfill historico")
    parser.add_argument("--backfill-only", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Compare IEX/SIP/Yahoo historicos de uma sessao")
    parser.add_argument("--live-compare", action="store_true", help="IEX WS e Yahoo REST simultaneos")
    parser.add_argument("--live-audit", nargs="?", const="latest", help="Auditoria live com SIP historico; opcional run_id")
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--report-seconds", type=float, default=60, help="Intervalo dos relatorios live em segundos")
    parser.add_argument("--report-dir", default="output/alpaca_iex", help="Diretorio local dos relatorios JSON")
    parser.add_argument("--live-report", nargs="?", const="latest", help="Exporta coleta ativa ou encerrada; opcional run_id")
    args = parser.parse_args()
    if sum(bool(x) for x in (args.compare, args.live_compare, args.live_audit, args.backfill_only, args.live_report)) > 1:
        parser.error("Escolha somente um modo de pesquisa")
    if args.poll_seconds < 5:
        parser.error("--poll-seconds deve ser >= 5")
    if not 10 <= args.report_seconds <= 86400:
        parser.error("--report-seconds deve estar entre 10 e 86400")
    args.symbol = args.symbol.strip().upper()
    if not args.symbol or not all(c.isalnum() or c in ".-" for c in args.symbol):
        parser.error("Informe um unico ticker valido")
    if args.history_sessions < 0 or (args.duration_minutes is not None and args.duration_minutes <= 0):
        parser.error("Parametros de tempo invalidos")
    if urlsplit(args.mongo_uri).hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Este teste aceita apenas MongoDB local")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.live_report:
        with MongoClient(args.mongo_uri, tz_aware=True, tzinfo=UTC, serverSelectionTimeoutMS=5000) as client:
            client.admin.command("ping")
            try:
                write_live_report(args, client[args.db], None if args.live_report == "latest" else args.live_report)
            except ValueError as exc:
                parser.error(str(exc))
        return
    load_dotenv(Path(__file__).resolve().parent / ".env")
    api_key = (os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
               or os.getenv("APCA_API_KEY_ID"))
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
    if not api_key or not secret:
        parser.error("Configure ALPACA_API_KEY_ID (ou ALPACA_API_KEY) e ALPACA_SECRET_KEY no .env local")
    with MongoClient(args.mongo_uri, tz_aware=True, tzinfo=UTC, serverSelectionTimeoutMS=5000) as client:
        client.admin.command("ping")
        LOG.info("MongoDB connected | database=%s", args.db)
        collector = Collector(args, api_key, secret, client[args.db])
        try:
            if args.live_compare:
                live_compare(collector, client[args.db])
            elif args.live_audit:
                audit_live(collector, client[args.db], None if args.live_audit == "latest" else args.live_audit)
            elif args.compare:
                compare_session(collector, client[args.db])
            else:
                collector.run()
        finally:
            collector.http.close()


if __name__ == "__main__":
    main()
