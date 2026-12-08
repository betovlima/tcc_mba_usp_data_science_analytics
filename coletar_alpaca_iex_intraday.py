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
    args = parser.parse_args()
    args.symbol = args.symbol.strip().upper()
    if not args.symbol or not all(c.isalnum() or c in ".-" for c in args.symbol):
        parser.error("Informe um unico ticker valido")
    if args.history_sessions < 0 or (args.duration_minutes is not None and args.duration_minutes <= 0):
        parser.error("Parametros de tempo invalidos")
    if urlsplit(args.mongo_uri).hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Este teste aceita apenas MongoDB local")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv(Path(__file__).resolve().parent / ".env")
    api_key = (os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
               or os.getenv("APCA_API_KEY_ID"))
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
    if not api_key or not secret:
        parser.error("Configure ALPACA_API_KEY_ID (ou ALPACA_API_KEY) e ALPACA_SECRET_KEY no .env local")
    with MongoClient(args.mongo_uri, tz_aware=True, tzinfo=UTC, serverSelectionTimeoutMS=5000) as client:
        client.admin.command("ping")
        collector = Collector(args, api_key, secret, client[args.db])
        try:
            if args.compare:
                compare_session(collector, client[args.db])
            else:
                collector.run()
        finally:
            collector.http.close()


if __name__ == "__main__":
    main()
