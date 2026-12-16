#!/usr/bin/env python3
"""Exporta barras históricas sem filtros de preço ou movimento.
Python 3.10+; Yahoo: python -m pip install yfinance tzdata
Uso: python scripts/mcl_collect_alpaca_geometry.py --provider yahoo
Padrão: CAPR, 07 a 11/12/2026 em 1m e 5m; 04/12 em 5m (warmup ATR).
Alpaca permanece disponível somente com --provider alpaca; requer python-dotenv.
Nenhuma troca de provedor ou preenchimento de lacunas é realizado.
Estudo da abertura MCL-074:
  python scripts/mcl_collect_alpaca_geometry.py --opening-study --provider alpaca --feed sip
Coleta 1m e 5m dos 23 pregões-alvo de 10/11 a 11/12/2026,
mais 5m do pregão imediatamente anterior de cada ativo para o ATR.
Pesquisa Intraday exclusivamente 5m (02 a 15/12/2026):
  python scripts/mcl_collect_alpaca_geometry.py --intraday-5m-study --provider alpaca --feed sip
Inclui 20 pregões anteriores por ativo para aquecimento; não coleta 1m.
O ZIP distingue os dois planos históricos do Rotation; não os trata como
uma única revisão do Rotation. Preços são consultados na fonte a cada execução.
"""
import argparse
import csv
import io
import json
import math
import os
import time
import zipfile
from datetime import date, datetime, time as clock, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
from pathlib import Path

DEFAULT = [
    "2026-12-04:CAPR",  # warmup anterior à semana de teste
    "2026-12-07:CAPR", "2026-12-08:CAPR", "2026-12-09:CAPR",
    "2026-12-10:CAPR", "2026-12-11:CAPR",
]
# Frozen evaluation dates/targets from the two exported rotation_plan.csv files.
# These are session identifiers, not fixed historical quotes.
OPENING_STUDY = [
    ("2026-11-10", "ADEA"), ("2026-11-11", "ADEA"),
    ("2026-11-12", "CAT"), ("2026-11-13", "CAT"),
    ("2026-11-16", "CAT"), ("2026-11-17", "CAT"),
    ("2026-11-18", "ADEA"), ("2026-11-19", "ADEA"),
    ("2026-11-20", "ADEA"), ("2026-11-23", "ADEA"),
    ("2026-11-24", "CAT"), ("2026-11-25", "CAT"),
    ("2026-11-27", "AVGO"),
    ("2026-11-30", "CAPR"), ("2026-12-01", "CAPR"),
    ("2026-12-02", "CAPR"), ("2026-12-03", "CAPR"),
    ("2026-12-04", "CAPR"), ("2026-12-07", "CAPR"),
    ("2026-12-08", "CAPR"), ("2026-12-09", "CAPR"),
    ("2026-12-10", "CAPR"), ("2026-12-11", "CAPR"),
]
# Actual regular-session calendar for this frozen study: Thanksgiving is
# excluded; Friday 27 Nov closes at 13:00 New York (42 native 5m bars).
OPENING_STUDY_EARLY_CLOSE = {date(2026, 11, 27): clock(13)}
OPENING_STUDY_COHORTS = {
    "additional": {
        "source_job_id": "7fa3f8ffddf34b17b3ff6f6c98c69047",
        "rotation_strategy_id": "candidate-a-conservative-stateful-2026-08-eacf2298-41254743",
        "rotation_revision": 1,
        "rotation_configuration_hash": "fac52b7e8ba25a916b5570a69de29a2fc970ffb1166868aa8de26330dba9dc67",
    },
    "capr_reference": {
        "source_job_id": "5460387493dc4195a9e405dd2671c6eb",
        "rotation_strategy_id": "strategy-f4ae877f89ff44eab156da7d16c7bf85",
        "rotation_revision": 1,
        "rotation_configuration_hash": "1a63377f41c7344f646ef1b8f0f3b8ffa83b98f52222b5b32974a9d09890db63",
    },
}


def opening_study_plan():
    previous = date(2026, 11, 9)
    requests = {}
    targets = []
    for index, (day_text, symbol) in enumerate(OPENING_STUDY):
        day = date.fromisoformat(day_text)
        cohort = "additional" if index < 13 else "capr_reference"
        targets.append(dict(date=day_text, symbol=symbol, cohort=cohort,
                            previous_session=previous.isoformat(),
                            **OPENING_STUDY_COHORTS[cohort]))
        requests.setdefault((previous, symbol), set()).add(5)
        requests.setdefault((day, symbol), set()).update((1, 5))
        previous = day
    return targets, {key: sorted(value) for key, value in sorted(requests.items())}


# Fixed evaluation dates, not fixed prices. Dec 2-11 come from the earlier
# exported CAPR plan; Dec 14-15 from CAPR audit context, not a new Rotation export.
INTRADAY_5M_DATES = tuple(date(2026, 12, d) for d in (2,3,4,7,8,9,10,11,14,15))
INTRADAY_5M_WARMUP = 20

def intraday_5m_plan(overrides=None):
    # Calendar for the bounded Nov-Dec 2026 research period.
    # Thanksgiving is closed; Nov 27 has a 13:00 New York close.
    selected = {day: "CAPR" for day in INTRADAY_5M_DATES}
    explicit = {}
    for item in overrides or []:
        day, symbol = parse_session(item)
        if day not in selected or day in explicit:
            raise ValueError("Use uma única sessão por data-alvo (02 a 15/12/2026)")
        explicit[day] = symbol
    selected.update(explicit)
    requests, targets = {}, []
    for day, symbol in sorted(selected.items()):
        prior, cursor = [], day
        while len(prior) < INTRADAY_5M_WARMUP:
            cursor -= timedelta(days=1)
            if cursor.weekday() < 5 and cursor != date(2026,11,26):
                prior.append(cursor)
        prior.reverse()
        for warm in prior:
            requests[(warm, symbol)] = [5]
        requests[(day, symbol)] = [5]
        targets.append(dict(date=day.isoformat(), symbol=symbol,
            plan_source=("explicit_session" if day in explicit else
                         "prior_exported_capr_plan" if day.day <= 11 else
                         "capr_audit_reference_unverified_rotation"),
            warmup_sessions=[d.isoformat() for d in prior]))
    return targets, dict(sorted(requests.items()))


DEFAULT_MINUTES = (1, 5)
CHUNK_MINUTES = 90
URL = "https://data.alpaca.markets/v2/stocks/bars"
UTC = timezone.utc
FIELDS = ["date", "symbol", "feed", "adjustment", "minutes", "start_utc",
          "end_utc", "start_asuncion", "end_asuncion", "open", "high",
          "low", "close", "volume", "trade_count", "vwap"]

def parse_session(value):
    day, symbol = value.split(":", 1)
    symbol = symbol.strip().upper()
    if not symbol or not all(c.isalnum() or c in ".-" for c in symbol):
        raise ValueError("Símbolo inválido")
    return date.fromisoformat(day), symbol

def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)

def request_json(params, headers):
    for attempt in range(4):
        try:
            req = Request(URL + "?" + urlencode(params), headers=headers)
            with urlopen(req, timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"Alpaca HTTP {exc.code}; confira feed e acesso") from None
            time.sleep(2**attempt)
        except (URLError, TimeoutError):
            if attempt == 3:
                raise RuntimeError("Falha de conexão após quatro tentativas") from None
            time.sleep(2**attempt)

def fetch(symbol, minutes, start, end, feed, headers):
    params = dict(symbols=symbol, timeframe=f"{minutes}Min",
                  start=start.isoformat(), end=(end-timedelta(microseconds=1)).isoformat(),
                  limit=10000, feed=feed, adjustment="raw", sort="asc")
    raw, seen = [], set()
    while True:
        payload = request_json(params, headers)
        raw.extend((payload.get("bars") or {}).get(symbol, []))
        token = payload.get("next_page_token")
        if not token:
            break
        if token in seen:
            raise RuntimeError("Token de paginação repetido")
        seen.add(token)
        params["page_token"] = token
    return raw

def fetch_session(symbol, minutes, start, end, feed, headers):
    # 90 minutos mantém o alinhamento da grade em 1, 5 e 10 minutos.
    # Cada bloco é [start, end); fetch() já exclui o limite direito.
    # Se um bloco falhar, preservamos os demais e registramos a falha.
    raw, failures = [], []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(minutes=CHUNK_MINUTES), end)
        try:
            raw.extend(fetch(symbol, minutes, cursor, chunk_end, feed, headers))
        except (RuntimeError, ValueError, KeyError) as exc:
            failures.append(dict(start_utc=cursor.isoformat(),
                                 end_utc=chunk_end.isoformat(), error=str(exc)))
        cursor = chunk_end
    return raw, failures

def fetch_yahoo(symbol, minutes, start, end):
    """Use direct native Yahoo intervals; do not synthesize 5m from 1m."""
    import yfinance as yf
    if minutes not in (1, 5):
        raise ValueError("Yahoo: somente 1m e 5m neste coletor")
    for attempt in range(3):
        try:
            frame = yf.Ticker(symbol).history(
                start=start, end=end, interval=f"{minutes}m",
                auto_adjust=False, actions=False, prepost=False,
                repair=False, timeout=30, raise_errors=True)
            if frame.empty:
                raise RuntimeError("Yahoo retornou zero candles")
            if frame.index.tz is None:
                raise RuntimeError("Yahoo retornou timestamps sem fuso horário")
            raw = []
            for at, bar in frame.iterrows():
                def number(key):
                    value = float(bar[key])
                    return value if math.isfinite(value) else None
                raw.append(dict(t=at.tz_convert("UTC").isoformat(),
                                o=number("Open"), h=number("High"),
                                l=number("Low"), c=number("Close"),
                                v=number("Volume") if "Volume" in bar else None))
            return raw, []
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Yahoo {minutes}m: {type(exc).__name__}: {exc}") from None
            time.sleep(2**attempt)


def audit(raw, day, symbol, minutes, start, end, feed, py):
    step = timedelta(minutes=minutes)
    expected = {start + i*step for i in range(int((end-start)/step))}
    by_time, duplicates, outside, off_grid, invalid = {}, [], [], [], []
    for bar in raw:
        t = stamp(bar["t"])
        if t < start or t + step > end:
            outside.append(t.isoformat())
            continue
        if t not in expected:
            off_grid.append(t.isoformat())
            continue
        if t in by_time:
            duplicates.append(t.isoformat())
            continue
        o, h, l, c = (bar[k] for k in ("o", "h", "l", "c"))
        if any(v is None or not math.isfinite(v) for v in (o,h,l,c)) or not (0 < l <= min(o,c) <= max(o,c) <= h):
            invalid.append(t.isoformat())
            continue
        by_time[t] = bar
    rows = []
    for t, bar in sorted(by_time.items()):
        e = t + step
        rows.append(dict(zip(FIELDS, [day.isoformat(), symbol, feed, "raw",
            minutes, t.isoformat(), e.isoformat(), t.astimezone(py).isoformat(),
            e.astimezone(py).isoformat(), bar["o"], bar["h"], bar["l"], bar["c"],
            bar.get("v"), bar.get("n"), bar.get("vw")])))
    missing = sorted(expected - by_time.keys())
    report = dict(date=day.isoformat(), symbol=symbol, feed=feed, minutes=minutes,
                  expected=len(expected), received=len(raw), valid=len(rows),
                  missing=[t.isoformat() for t in missing],
                  coverage_pct=100*len(rows)/len(expected), duplicates=duplicates,
                  outside=outside, off_grid=off_grid, invalid=invalid,
                  complete=not (missing or duplicates or outside or off_grid or invalid))
    return rows, report

def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", action="append", help="YYYY-MM-DD:SYMBOL; repita se necessário")
    ap.add_argument("--opening-study", action="store_true",
                    help="Plano MCL-074: 23 pregões-alvo + warmup 5m por ativo; exige Alpaca SIP")
    ap.add_argument("--intraday-5m-study", action="store_true",
                    help="Intraday 02–15/12/2026, somente 5m, mais 20 pregões de warmup por ativo; --session permite corrigir o plano")
    ap.add_argument("--provider", choices=("yahoo","alpaca"), default="yahoo")
    ap.add_argument("--feed", choices=("sip","iex"), default="sip")
    ap.add_argument("--minutes", action="append", type=int, choices=(1, 5, 10),
                    help="Timeframe em minutos; repita para incluir outros (padrão: 1 e 5)")
    ap.add_argument("--output", help="Caminho ZIP; padrão depende do provedor")
    ap.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env", help="Arquivo .env local (padrão: raiz do TCC)")
    args = ap.parse_args()
    targets, study_requests = [], {}
    if args.opening_study and args.intraday_5m_study:
        ap.error("Escolha somente um perfil de pesquisa")
    if args.intraday_5m_study:
        if args.minutes:
            ap.error("--intraday-5m-study usa exclusivamente 5m")
        try:
            targets, study_requests = intraday_5m_plan(args.session)
        except ValueError as exc:
            ap.error(str(exc))
        sessions = list(study_requests)
        timeframes = [5]
    elif args.opening_study:
        if args.session or args.minutes:
            ap.error("--opening-study já define datas, ativos e intervalos; não combine com --session ou --minutes")
        if args.provider != "alpaca" or args.feed != "sip":
            ap.error("--opening-study exige --provider alpaca --feed sip")
        targets, study_requests = opening_study_plan()
        sessions = list(study_requests)
        timeframes = [1, 5]
    else:
        sessions = list(dict.fromkeys(parse_session(s) for s in (args.session or DEFAULT)))
        timeframes = list(dict.fromkeys(args.minutes or DEFAULT_MINUTES))
    ny, py = ZoneInfo("America/New_York"), ZoneInfo("America/Asuncion")
    if args.provider == "yahoo" and any(m not in (1,5) for m in timeframes):
        ap.error("Yahoo aceita apenas --minutes 1 e --minutes 5")
    if args.output is None:
        args.output = ("mcl074_alpaca_sip_abertura_2026-11-10_2026-12-11.zip"
                       if args.opening_study else
                       f"mcl_intraday_5m_{args.provider}_{args.feed if args.provider == 'alpaca' else 'native'}_2026-12-02_15.zip"
                       if args.intraday_5m_study else f"mcl_{args.provider}_capr_2026-12-04_11.zip")
    feed = "yahoo" if args.provider == "yahoo" else args.feed
    headers = {}
    if args.provider == "alpaca":
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=args.env_file, override=False)
        key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY") or os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_KEY_ID") or os.getenv("ALPACA_KEY")
        secret = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY") or os.getenv("ALPACA_API_SECRET") or os.getenv("ALPACA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET")
        if not key or not secret:
            ap.error("Credenciais Alpaca ausentes. Confira os nomes das variáveis no .env local ou no ambiente.")
        headers = {"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret}
    reports = []
    combined = []
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for day, symbol in sessions:
            # The opening-study calendar explicitly includes the shortened
            # 27 Nov session. Other custom dates retain the original full-session
            # contract. Any absent slots are reported, not fabricated.
            start = datetime.combine(day, clock(9,30),ny).astimezone(UTC)
            closing = OPENING_STUDY_EARLY_CLOSE.get(day, clock(16)) if (args.opening_study or args.intraday_5m_study) else clock(16)
            end = datetime.combine(day, closing, ny).astimezone(UTC)
            # Only the 5m warmup is needed on Dec 4; it is outside the short
            # Yahoo 1m history window. Explicit custom sessions are not changed.
            selected = [5] if (args.provider == "yahoo" and args.session is None
                               and args.minutes is None and day == date(2026,12,4)) else timeframes
            if args.opening_study or args.intraday_5m_study:
                selected = study_requests[(day, symbol)]
            for minutes in selected:
                prefix=f"{day}_{symbol}_{minutes}min"
                try:
                    if args.provider == "yahoo":
                        raw, failures = fetch_yahoo(symbol,minutes,start,end)
                    else:
                        raw, failures = fetch_session(symbol,minutes,start,end,feed,headers)
                    archive.writestr("raw/"+prefix+".json",json.dumps(raw,ensure_ascii=False))
                    rows, report = audit(raw,day,symbol,minutes,start,end,feed,py)
                    report["failed_chunks"] = failures
                    report["complete"] = report["complete"] and not failures
                    archive.writestr("csv/"+prefix+".csv",csv_text(rows))
                    combined.extend(rows)
                    reports.append(report)
                    print(f"{prefix}: {report['valid']}/{report['expected']} barras",flush=True)
                except (RuntimeError, ValueError, KeyError) as exc:
                    reports.append(dict(date=day.isoformat(),symbol=symbol,minutes=minutes,
                                        feed=feed,complete=False,error=str(exc)))
                    print(f"{prefix}: {exc}",flush=True)
        archive.writestr("candles.csv",csv_text(combined))
        archive.writestr("coverage.json",json.dumps(reports,ensure_ascii=False,indent=2))
        if args.opening_study:
            # A missing 1m bar is reported, never imputed. Warmup data may also
            # be an evaluation session for the same asset.
            index = {(r["date"], r["symbol"], r["minutes"]): r for r in reports}
            study_rows = []
            for target in targets:
                day, symbol = target["date"], target["symbol"]
                prior = target["previous_session"]
                dependencies = {
                    "target_1m": index.get((day, symbol, 1)),
                    "target_5m": index.get((day, symbol, 5)),
                    "warmup_5m": index.get((prior, symbol, 5)),
                }
                study_rows.append(dict(**target, coverage=dependencies,
                    complete=all(r is not None and r.get("complete", False)
                                 for r in dependencies.values())))
            archive.writestr("opening_study_plan.json", json.dumps(study_rows, ensure_ascii=False, indent=2))
        if args.intraday_5m_study:
            index = {(r["date"], r["symbol"], r["minutes"]): r for r in reports}
            study_rows = []
            for target in targets:
                day, symbol = target["date"], target["symbol"]
                deps = [index.get((d, symbol, 5)) for d in target["warmup_sessions"]]
                evaluation = index.get((day, symbol, 5))
                study_rows.append(dict(**target,
                    evaluation_coverage=evaluation,
                    warmup_coverage=deps,
                    complete=all(r is not None and r.get("complete", False)
                                 for r in [evaluation, *deps])))
            archive.writestr("intraday_5m_study_plan.json", json.dumps(study_rows, ensure_ascii=False, indent=2))
        archive.writestr("metadata.json",json.dumps(dict(provider=args.provider,feed=feed,adjustment="raw",
            timeframes=timeframes, chunk_minutes=CHUNK_MINUTES if args.provider == "alpaca" else None,
            requested_sessions=[dict(date=day.isoformat(), symbol=symbol) for day,symbol in sessions],
            session=("XNYS regular; 27/11/2026 09:30-13:00 America/New_York"
                     if (args.opening_study or args.intraday_5m_study) else "09:30-16:00 America/New_York"),
            profile="mcl074_opening_study" if args.opening_study else
                    "intraday_5m_study" if args.intraday_5m_study else "default",
            target_sessions=targets if (args.opening_study or args.intraday_5m_study) else None,
            warmup_sessions_per_target=INTRADAY_5M_WARMUP if args.intraday_5m_study else None,
            collected_utc=datetime.now(UTC).isoformat(),
            source="Yahoo Finance via yfinance" if args.provider == "yahoo" else URL,
            requested_intervals=[dict(date=r["date"], symbol=r["symbol"], minutes=r["minutes"]) for r in reports]),indent=2))
    print(f"Arquivo: {args.output}")
    if not all(r["complete"] for r in reports):
        print("ATENÇÃO: cobertura incompleta; confira coverage.json. Nenhuma lacuna foi preenchida.")
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
