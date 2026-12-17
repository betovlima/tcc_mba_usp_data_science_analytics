"""Teste isolado da Tradier (Live): somente dados de mercado, sem ordens.

Na raiz do TCC, acrescente TRADIER_API_TOKEN ao .env local (ignorado pelo Git).
Dependencias: python -m pip install python-dotenv "websockets>=14,<17" tzdata
Exemplo: python testar_tradier_acesso.py --symbol CAPR --session 2026-12-16
Use --ws-seconds 0 para testar exclusivamente REST. No Spyder: %run com os
mesmos argumentos. Resultados em output/tradier_access/, sem credenciais.
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
BASE = "https://api.tradier.com/v1"
WS_URL = "wss://ws.tradier.com/v1/markets/events"
NY = ZoneInfo("America/New_York")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect())


def now():
    return datetime.now(timezone.utc)


def call(token, path, params=None, method="GET"):
    # Lista fechada: nunca acessa contas, ordens ou endpoints de execucao.
    allowed = {("GET", "/markets/quotes"), ("GET", "/markets/timesales"),
               ("POST", "/markets/events/session")}
    if (method, path) not in allowed:
        raise ValueError("Endpoint nao permitido neste teste")
    url = BASE + path + ("?" + urlencode(params) if params else "")
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if method == "POST":
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = Request(url, headers=headers, method=method, data=b"" if method == "POST" else None)
    start = time.monotonic()
    try:
        with OPENER.open(req, timeout=15) as response:
            payload = json.load(response)
            status = response.status
    except HTTPError as exc:
        return {"status": "http_error", "http_status": exc.code}, None
    except (URLError, OSError, ValueError):
        return {"status": "connection_or_json_error"}, None
    return {"status": "ok", "http_status": status,
            "request_ms": round((time.monotonic() - start) * 1000, 1)}, payload


def rows(value):
    # A Tradier pode retornar um objeto singular, lista ou null.
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def selected(record, fields):
    return {key: record[key] for key in fields if key in record}


def quote(token, symbol):
    status, payload = call(token, "/markets/quotes", {"symbols": symbol})
    if status["status"] == "ok":
        quotes = payload.get("quotes") if isinstance(payload, dict) else None
        records = rows(quotes.get("quote") if isinstance(quotes, dict) else None)
        records = [r for r in records if r.get("symbol") == symbol and r.get("last") is not None]
        status["status"] = "ok" if records else "no_data"
        status["quotes"] = [selected(r, ("symbol", "last", "bid", "ask", "trade_date", "volume"))
                            for r in records]
    return status


def candles(token, symbol, session, minutes):
    status, payload = call(token, "/markets/timesales", {
        "symbol": symbol, "interval": f"{minutes}min", "session_filter": "open",
        "start": f"{session} 09:30", "end": f"{session} 16:00"})
    if status["status"] == "ok":
        series = payload.get("series") if isinstance(payload, dict) else None
        data = rows(series.get("data") if isinstance(series, dict) else None)
        fields = ("time", "timestamp", "open", "high", "low", "close", "volume", "price")
        data = [selected(r, fields) for r in data if all(r.get(k) is not None for k in
                ("open", "high", "low", "close", "volume"))]
        status.update(status="ok" if data else "no_data", count=len(data), candles=data)
    return status


def stream(token, symbol, seconds):
    if not seconds:
        return {"status": "skipped"}
    try:
        from websockets.sync.client import connect
    except ImportError:
        return {"status": "missing_websockets"}
    result, payload = call(token, "/markets/events/session", method="POST")
    if result["status"] != "ok":
        return result
    session = payload.get("stream") if isinstance(payload, dict) else None
    session_id = session.get("sessionid") if isinstance(session, dict) else None
    if not session_id:
        return {"status": "no_session_id"}
    counts = Counter()
    samples = []
    first_event_ms = None
    start = time.monotonic()
    try:
        with connect(WS_URL, open_timeout=10, close_timeout=2, compression=None) as ws:
            ws.send(json.dumps({"symbols": [symbol], "filter": ["quote", "trade"],
                                "sessionid": session_id, "linebreak": True}))
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                try:
                    message = ws.recv(timeout=max(0.01, deadline - time.monotonic()))
                except TimeoutError:
                    break
                received = now()
                for line in message.splitlines():
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        continue
                    if "error" in event:
                        return {"status": "subscription_error", "counts": dict(counts)}
                    kind = event.get("type")
                    if kind not in ("quote", "trade") or event.get("symbol") != symbol:
                        continue
                    counts[kind] += 1
                    if first_event_ms is None:
                        first_event_ms = round((time.monotonic() - start) * 1000, 1)
                    if len(samples) < 20:
                        sample = selected(event, ("type", "symbol", "date", "biddate", "askdate",
                                                  "bid", "ask", "price", "size", "exch"))
                        sample["received_utc"] = received.isoformat()
                        samples.append(sample)
    except Exception as exc:
        # Nao exibe mensagens brutas: podem incluir dados de sessao.
        return {"status": "stream_error", "error_type": type(exc).__name__, "counts": dict(counts)}
    return {"status": "ok" if counts else "connected_no_events", "counts": dict(counts),
            "first_event_ms": first_event_ms, "sample_events": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="CAPR", type=str.upper)
    parser.add_argument("--session", type=date.fromisoformat, default=datetime.now(NY).date())
    parser.add_argument("--ws-seconds", type=int, default=30)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Z0-9.\-]{1,15}", args.symbol):
        parser.error("Ticker invalido")
    if not 0 <= args.ws_seconds <= 300:
        parser.error("--ws-seconds deve estar entre 0 e 300")
    load_dotenv(ROOT / ".env")
    token = os.getenv("TRADIER_API_TOKEN", "").strip()
    if not token:
        parser.exit(2, "Defina TRADIER_API_TOKEN no .env local (token Live).\n")
    report = {"source": "tradier_live", "symbol": args.symbol,
              "session_ny": args.session.isoformat(), "started_utc": now().isoformat()}
    report["quote"] = quote(token, args.symbol)
    print("Cotacao:", report["quote"].get("status"), report["quote"].get("http_status", ""))
    if report["quote"].get("http_status") in (401, 403):
        print("Verifique o token Live e as permissoes. Nenhuma outra chamada sera feita.")
    else:
        for minutes in (1, 5):
            name = f"candles_{minutes}min"
            report[name] = candles(token, args.symbol, args.session, minutes)
            print(name, report[name]["status"], "quantidade:", report[name].get("count", 0))
        print(f"WebSocket: aguardando eventos por ate {args.ws_seconds}s...", flush=True)
        report["websocket"] = stream(token, args.symbol, args.ws_seconds)
        print("WebSocket:", report["websocket"]["status"], report["websocket"].get("counts", {}))
    report["finished_utc"] = now().isoformat()
    out = ROOT / "output" / "tradier_access"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"tradier_{args.symbol}_{now():%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Relatorio:", path)
    # A ausencia de dados nao confirma a disponibilidade do servico. Fora de
    # mercado, connected_no_events tambem nao valida o fluxo de eventos.
    parts = [report.get(k, {}).get("status") for k in ("quote", "candles_1min", "candles_5min")]
    ws_ok = report.get("websocket", {}).get("status") in ("ok", "skipped")
    return 0 if all(p == "ok" for p in parts) and ws_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
