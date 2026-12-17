"""Teste isolado da Tradier (Live): somente dados de mercado, sem ordens.

Na raiz do TCC, acrescente TRADIER_API_TOKEN ao .env local (ignorado pelo Git).
Dependencias: python -m pip install python-dotenv "websockets>=14,<17" tzdata
Exemplo: python testar_tradier_acesso.py --symbol CAPR --session 2026-12-16
Use --ws-seconds 0 para testar exclusivamente REST. No Spyder: %run com os
mesmos argumentos. Resultados em output/tradier_access/, sem credenciais.

Pesquisa historica de volume (Alpaca SIP 5Min, raw; sem Tradier ou ordens):
python testar_tradier_acesso.py --export-ohlcv --start 2026-11-02 --end 2026-12-01 --symbols CAPR DNN MKSI
Usa as chaves Alpaca ja configuradas no .env e exporta ZIP em output/ohlcv_research/.
"""
import argparse
import csv
import io
import json
import math
import os
import re
import time
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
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


ALPACA_BARS = "https://data.alpaca.markets/v2/stocks/bars"
SOURCE = "Alpaca SIP (5Min, raw)"
FIVE_MINUTES = timedelta(minutes=5)
OHLCV_FIELDS = ("symbol", "session", "source", "phase", "at", "open", "high",
                "low", "close", "volume", "trade_count", "vwap")
COVERAGE_FIELDS = ("symbol", "session", "phase", "expected", "observed",
                   "missing", "status", "missing_at_utc")


class HistoricalError(Exception):
    """Mensagem controlada, sem headers, credenciais ou URL de paginacao."""


def historical_page(api_key, secret, params):
    req = Request(ALPACA_BARS + "?" + urlencode(params), headers={
        "APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret,
        "Accept": "application/json"}, method="GET")
    for attempt in range(4):
        try:
            with OPENER.open(req, timeout=30) as response:
                payload = json.load(response)
            if not isinstance(payload, dict) or not isinstance(payload.get("bars"), dict):
                raise HistoricalError("invalid_response")
            return payload
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise HistoricalError(f"http_{exc.code}") from None
            retry_after = exc.headers.get("Retry-After", "")
            delay = min(60, int(retry_after)) if retry_after.isdigit() else 2 ** (attempt + 1)
        except (URLError, OSError, ValueError):
            if attempt == 3:
                raise HistoricalError("connection_or_json_error") from None
            delay = 2 ** (attempt + 1)
        time.sleep(max(1, delay))
    raise HistoricalError("retry_exhausted")


def research_sessions(start, end):
    # Reutiliza o calendario ja presente no requirements.txt do TCC:
    # feriados, fechamento antecipado e mudanca de horario NY.
    import exchange_calendars as xcals

    # Margens para que intervalos iniciados/terminados em feriados ou fins
    # de semana tambem estejam dentro dos limites internos do calendario.
    cal = xcals.get_calendar("XNYS", start=(start - timedelta(days=7)).isoformat(),
                             end=(end + timedelta(days=7)).isoformat())
    result = {}
    cutoff = now() - timedelta(minutes=15)
    for day in cal.sessions_in_range(start.isoformat(), end.isoformat()):
        opening = cal.session_open(day).to_pydatetime()
        closing = cal.session_close(day).to_pydatetime()
        if closing > cutoff:
            raise HistoricalError("session_not_closed_or_recent")
        result[day.date().isoformat()] = [
            opening + i * FIVE_MINUTES for i in range(int((closing - opening) / FIVE_MINUTES))]
    return result


def normalize_bar(symbol, bar, expected, evaluation_start):
    at = datetime.fromisoformat(bar["t"].replace("Z", "+00:00"))
    if at.tzinfo is None:
        raise ValueError("timestamp_without_timezone")
    at = at.astimezone(timezone.utc)
    if at not in expected:
        return None  # pre/pos-mercado, nunca entra na simulacao
    prices = [float(bar[k]) for k in ("o", "h", "l", "c")]
    o, h, low, c = prices
    volume = float(bar["v"])
    if (not all(math.isfinite(p) and p > 0 for p in prices)
            or not low <= min(o, c) <= max(o, c) <= h
            or not math.isfinite(volume) or volume < 0 or not volume.is_integer()):
        raise ValueError("invalid_ohlcv")
    day = expected[at]
    return {"symbol": symbol, "session": day, "source": SOURCE,
            "phase": "warmup" if day < evaluation_start.isoformat() else "evaluation_window",
            "at": at.isoformat(), "open": o, "high": h, "low": low, "close": c,
            "volume": int(volume), "trade_count": bar.get("n"), "vwap": bar.get("vw")}


def collect_symbol(symbol, api_key, secret, sessions, evaluation_start, page_reader=historical_page):
    expected = {t: day for day, timestamps in sessions.items() for t in timestamps}
    records, conflicts, seen_tokens = {}, set(), set()
    diagnostic = {"symbol": symbol, "pages": 0, "invalid": 0, "duplicates": 0,
                  "conflicting": 0, "outside_session": 0, "request_error": None}
    if not expected:
        return [], diagnostic
    params = {"symbols": symbol, "timeframe": "5Min", "feed": "sip", "adjustment": "raw",
              "start": min(expected).isoformat(), "end": max(expected).isoformat(),
              "limit": 10000, "sort": "asc"}
    while True:
        try:
            payload = page_reader(api_key, secret, params)
        except HistoricalError as exc:
            diagnostic["request_error"] = str(exc)
            break
        diagnostic["pages"] += 1
        raw = payload["bars"].get(symbol, [])
        if not isinstance(raw, list):
            diagnostic["request_error"] = "invalid_bars"
            break
        for bar in raw:
            try:
                row = normalize_bar(symbol, bar, expected, evaluation_start)
            except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
                diagnostic["invalid"] += 1
                continue
            if row is None:
                diagnostic["outside_session"] += 1
                continue
            stamp = row["at"]
            if stamp in conflicts:
                continue
            if stamp in records:
                if records[stamp] == row:
                    diagnostic["duplicates"] += 1
                else:
                    diagnostic["conflicting"] += 1
                    records.pop(stamp)
                    conflicts.add(stamp)
            else:
                records[stamp] = row
        token = payload.get("next_page_token")
        if not token:
            break
        if not isinstance(token, str) or token in seen_tokens:
            diagnostic["request_error"] = "invalid_or_repeated_page_token"
            break
        seen_tokens.add(token)
        params["page_token"] = token
    return sorted(records.values(), key=lambda r: r["at"]), diagnostic


def session_coverage(symbol, sessions, records, evaluation_start):
    observed = {r["at"] for r in records}
    result = []
    for day, stamps in sessions.items():
        missing = [t.isoformat() for t in stamps if t.isoformat() not in observed]
        count = len(stamps) - len(missing)
        result.append({"symbol": symbol, "session": day,
                       "phase": "warmup" if day < evaluation_start.isoformat() else "evaluation_window",
                       "expected": len(stamps), "observed": count, "missing": len(missing),
                       "status": "complete" if not missing else ("partial" if count else "empty"),
                       "missing_at_utc": ";".join(missing)})
    return result


def as_csv(records, fields):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def export_ohlcv(args, api_key, secret, out_dir=None, page_reader=historical_page):
    started = now()
    history_start = args.start - timedelta(days=args.warmup_days)
    sessions = research_sessions(history_start, args.end)
    warmup_sessions = sum(day < args.start.isoformat() for day in sessions)
    if warmup_sessions < 5 or not any(day >= args.start.isoformat() for day in sessions):
        raise HistoricalError("insufficient_warmup_or_evaluation_sessions")
    candles_out, coverage, diagnostics = [], [], []
    for symbol in args.symbols:
        print(f"Coletando {symbol}: {history_start} a {args.end} (SIP, 5min, raw)...", flush=True)
        records, diag = collect_symbol(symbol, api_key, secret, sessions, args.start, page_reader)
        candles_out.extend(records)
        by_session = session_coverage(symbol, sessions, records, args.start)
        coverage.extend(by_session)
        diagnostics.append(diag)
        print(f"  {len(records)} candles, "
              f"{sum(r['status'] == 'complete' for r in by_session)}/{len(by_session)} sessoes completas"
              f" | erro: {diag['request_error'] or 'nenhum'}", flush=True)
    evaluation_rows = sum(r["phase"] == "evaluation_window" for r in candles_out)
    complete = bool(candles_out) and all(r["status"] == "complete" for r in coverage) and not any(
        d["request_error"] or d["invalid"] or d["conflicting"] for d in diagnostics)
    manifest = {"schema_version": 1, "source": SOURCE, "feed": "sip", "adjustment": "raw",
                "interval_minutes": 5, "volume_unit": "shares", "timezone": "UTC",
                "session_timezone": "America/New_York", "timestamp": "candle_start",
                "regular_session_only": True, "symbols": args.symbols,
                "evaluation_start": args.start.isoformat(), "evaluation_end": args.end.isoformat(),
                "history_start": history_start.isoformat(), "warmup_sessions": warmup_sessions,
                "evaluation_sessions": len(sessions) - warmup_sessions, "rows": len(candles_out),
                "evaluation_rows": evaluation_rows, "status": "complete" if complete else "partial",
                "diagnostics": diagnostics, "started_utc": started.isoformat(),
                "finished_utc": now().isoformat(),
                "notes": "Sem preenchimento de candles ausentes. Phase identifica a janela, nao a selecao Rotation."}
    out = out_dir or ROOT / "output" / "ohlcv_research"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"mct_ohlcv_sip_5m_{args.start}_{args.end}_{started:%Y%m%dT%H%M%S%fZ}.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("candles.csv", as_csv(candles_out, OHLCV_FIELDS))
        archive.writestr("coverage.csv", as_csv(coverage, COVERAGE_FIELDS))
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print("ZIP:", path)
    print("Cobertura:", manifest["status"], "| candles:", len(candles_out))
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="CAPR", type=str.upper)
    parser.add_argument("--session", type=date.fromisoformat, default=datetime.now(NY).date())
    parser.add_argument("--ws-seconds", type=int, default=30)
    parser.add_argument("--export-ohlcv", action="store_true", help="Exporta OHLCV historico Alpaca SIP em ZIP")
    parser.add_argument("--start", type=date.fromisoformat, help="Primeiro dia da janela de pesquisa")
    parser.add_argument("--end", type=date.fromisoformat, help="Ultimo dia da janela de pesquisa (inclusivo)")
    parser.add_argument("--symbols", nargs="+", type=str.upper, default=["CAPR", "DNN", "MKSI"])
    parser.add_argument("--warmup-days", type=int, default=24, help="Dias corridos anteriores para aquecimento")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if args.export_ohlcv:
        if args.start is None or args.end is None or args.start > args.end:
            parser.error("Informe --start e --end em ordem cronologica.")
        if args.end >= datetime.now(NY).date() or not 7 <= args.warmup_days <= 365:
            parser.error("Use somente datas anteriores a hoje e --warmup-days entre 7 e 365.")
        args.symbols = list(dict.fromkeys(args.symbols))
        if not all(re.fullmatch(r"[A-Z0-9.\-]{1,15}", s) for s in args.symbols):
            parser.error("Ticker invalido em --symbols")
        api_key = (os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
                   or os.getenv("APCA_API_KEY_ID") or "").strip()
        secret = (os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or "").strip()
        if not api_key or not secret:
            parser.exit(2, "Configure as chaves Alpaca no .env local.\n")
        try:
            return export_ohlcv(args, api_key, secret)
        except ImportError:
            parser.exit(2, "Instale exchange-calendars (ja incluido no requirements.txt do TCC).\n")
        except HistoricalError as exc:
            parser.exit(2, f"Coleta nao iniciada: {exc}\n")
    if not re.fullmatch(r"[A-Z0-9.\-]{1,15}", args.symbol):
        parser.error("Ticker invalido")
    if not 0 <= args.ws_seconds <= 300:
        parser.error("--ws-seconds deve estar entre 0 e 300")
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
