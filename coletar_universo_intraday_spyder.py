"""Coleta local OHLCV 5Min SIP para pesquisa Rotation + Intraday.

Spyder: abra este arquivo e execute F5. Terminal: python coletar_universo_intraday_spyder.py
Teste local sem rede: python coletar_universo_intraday_spyder.py --self-test
Reutiliza ASSETS e o carregador de .env do TCC. Nao modifica o snapshot oficial,
nao treina modelos, nao usa MongoDB/Railway e nao envia ordens.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import pandas as pd
import requests

from engine.configuracao import ASSETS

# %% Parametros da pesquisa (edite aqui antes de executar no Spyder)
ROOT = Path(__file__).resolve().parent
START_DATE = "2025-12-05"
END_DATE = "2026-12-04"
WARMUP_SESSIONS = 20
# None = universo integral. Para teste curto, use por exemplo ("CAPR", "DNN").
TEST_SYMBOLS = None
# False preserva inclusive as lacunas historicas ja consultadas.
# True consulta novamente somente os blocos mensais incompletos.
RETRY_INCOMPLETE = False
CACHE = ROOT / "dados" / ".intraday_sip_raw_5min_v1"
OUTPUT = ROOT / "output" / "intraday_universe_sip"
URL = "https://data.alpaca.markets/v2/stocks/bars"
SOURCE = "Alpaca SIP (5Min, raw)"
SCHEMA = "intraday_universe_sip_v1"
BAR = pd.Timedelta(minutes=5)
FIELDS = ("timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap")
COVERAGE_FIELDS = ("symbol", "session", "phase", "expected", "observed",
                   "missing", "status", "missing_at_utc")


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def calendar_grid(start, end, warmup):
    if warmup < 0 or pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("Intervalo ou warmup invalido.")
    cal = xcals.get_calendar("XNYS",
        start=pd.Timestamp(start) - pd.Timedelta(days=max(60, warmup * 3 + 30)),
        end=pd.Timestamp(end) + pd.Timedelta(days=7))
    selected = cal.sessions_in_range(start, end)
    if not len(selected):
        raise ValueError("Nenhum pregao no intervalo.")
    first = cal.session_offset(selected[0], -warmup)
    sessions = cal.sessions_in_range(first, selected[-1])
    grids = {}
    for s in sessions:
        op, cl = cal.session_open(s), cal.session_close(s)
        grids[str(s.date())] = pd.date_range(op, cl, freq=BAR, inclusive="left")
    last_close = cal.session_close(selected[-1])
    if last_close + pd.Timedelta(minutes=15, seconds=15) > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Ultimo pregao ainda nao disponivel integralmente no SIP.")
    return grids, str(selected[0].date())


def monthly_blocks(grids):
    blocks = {}
    for day in grids:
        blocks.setdefault(day[:7], []).append(day)
    return list(blocks.values())


def request_page(client, params):
    for attempt in range(5):
        try:
            response = client.get(URL, params=params, timeout=(10, 90))
        except requests.RequestException:
            if attempt == 4:
                raise RuntimeError("Alpaca SIP: falha de conexao apos 5 tentativas.") from None
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429 or 500 <= response.status_code <= 599:
            if attempt == 4:
                raise RuntimeError(f"Alpaca SIP: HTTP {response.status_code} apos 5 tentativas.")
            try:
                delay = float(response.headers.get("Retry-After", 0))
            except ValueError:
                delay = 0
            time.sleep(max(2 ** attempt, min(120, delay)))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Alpaca SIP: HTTP {response.status_code}. Confira credenciais e acesso SIP.")
        try:
            page = response.json()
        except ValueError:
            raise RuntimeError("Alpaca SIP: JSON invalido.") from None
        if not isinstance(page, dict) or not isinstance(page.get("bars"), dict):
            raise RuntimeError("Alpaca SIP: resposta sem objeto bars.")
        return page


def normalize_bar(row, at):
    values = [float(row[k]) for k in ("o", "h", "l", "c", "v")]
    o, h, l, c, v = values
    if (not all(math.isfinite(x) for x in values)
            or min(o, h, l, c) <= 0 or v < 0
            or h < max(o, l, c) or l > min(o, h, c)):
        raise ValueError(f"OHLCV invalido em {at}.")
    for k in ("n", "vw"):
        if row.get(k) is not None and not math.isfinite(float(row[k])):
            raise ValueError(f"Campo {k} invalido em {at}.")
    # Sem arredondamento de precos. Timestamps UTC indicam abertura do candle.
    return [at.isoformat(), row["o"], row["h"], row["l"], row["c"], row["v"],
            row.get("n"), row.get("vw")]


def collect_block(client, symbol, days, grids, fetch=request_page):
    allowed = {at: day for day in days for at in grids[day]}
    observed = {day: {} for day in days}
    params = dict(symbols=symbol, timeframe="5Min", feed="sip", adjustment="raw",
                  start=grids[days[0]][0].isoformat(),
                  end=grids[days[-1]][-1].isoformat(), sort="asc", limit=10000)
    tokens = set()
    pages = 0
    while True:
        page = fetch(client, dict(params))
        pages += 1
        for row in page["bars"].get(symbol) or []:
            at = pd.Timestamp(row["t"])
            if at.tzinfo is None:
                raise ValueError("Timestamp Alpaca sem timezone.")
            at = at.tz_convert("UTC")
            if at not in allowed:
                continue  # exclui pre-market, after-hours e slots fora da grade
            day = allowed[at]
            record = normalize_bar(row, at)
            old = observed[day].get(at)
            if old is not None and old != record:
                raise ValueError(f"Dois candles conflitantes: {symbol} {at}.")
            observed[day][at] = record
        token = page.get("next_page_token")
        if not token:
            break
        if token in tokens:
            raise RuntimeError("Alpaca SIP: token de paginacao repetido.")
        tokens.add(token)
        params["page_token"] = token
    return dict(schema=SCHEMA, source=SOURCE, symbol=symbol, days=days,
                fetched_at_utc=datetime.now(timezone.utc).isoformat(), pages=pages,
                sessions={d: [row for _, row in sorted(observed[d].items())] for d in days})


def inspect_day(symbol, day, rows, expected, analysis_start):
    by_at = {}
    for row in rows:
        at = pd.Timestamp(row[0])
        if at.tzinfo is None or at not in expected or at in by_at:
            raise ValueError(f"Cache fora da grade ou duplicado: {symbol} {day}.")
        if len(row) != len(FIELDS):
            raise ValueError(f"Cache invalido: {symbol} {day}.")
        normalize_bar(dict(zip(("o", "h", "l", "c", "v", "n", "vw"), row[1:])), at)
        by_at[at] = row
    missing = [at.isoformat() for at in expected if at not in by_at]
    status = "COMPLETE" if not missing else ("NO_BARS" if not by_at else "INCOMPLETE")
    return dict(symbol=symbol, session=day,
                phase="warmup" if day < analysis_start else "analysis",
                expected=len(expected), observed=len(by_at), missing=len(missing),
                status=status, missing_at_utc=";".join(missing))


def get_block(client, symbol, days, grids, analysis_start):
    path = CACHE / symbol / f"{days[0]}_{days[-1]}.json"
    if path.exists():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if (obj["schema"], obj["source"], obj["symbol"], obj["days"]) != (SCHEMA, SOURCE, symbol, days):
                raise ValueError("Metadados do cache divergentes.")
            coverage = [inspect_day(symbol, d, obj["sessions"][d], grids[d], analysis_start) for d in days]
            if not RETRY_INCOMPLETE or all(c["status"] == "COMPLETE" for c in coverage):
                return obj, "cache"
        except (ValueError, KeyError, TypeError):
            print(f"  Cache invalido, consultando novamente: {path.name}", flush=True)
    obj = collect_block(client, symbol, days, grids)
    # Nao registra download interrompido como ausencia de negociacao.
    for d in days:
        inspect_day(symbol, d, obj["sessions"][d], grids[d], analysis_start)
    atomic_json(path, obj)
    return obj, "download"


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


def run():
    from reproducao.dados import load_alpaca_credentials

    official = tuple(ASSETS)
    if len(official) != 75 or len(set(official)) != 75:
        raise RuntimeError("Esperados exatamente os 75 ativos oficiais do TCC. Confira ASSETS.")
    symbols = tuple(TEST_SYMBOLS) if TEST_SYMBOLS is not None else official
    if not symbols or len(set(symbols)) != len(symbols) or not set(symbols) <= set(official):
        raise ValueError("TEST_SYMBOLS deve ser um subconjunto valido de ASSETS.")
    grids, analysis_start = calendar_grid(START_DATE, END_DATE, WARMUP_SESSIONS)
    blocks = monthly_blocks(grids)
    # Pasta local separada por intervalo e universo; nao sobrescreve outras campanhas.
    key = hashlib.sha256(",".join(symbols).encode()).hexdigest()[:12]
    out = OUTPUT / f"{START_DATE}_{END_DATE}_warmup{WARMUP_SESSIONS}_{key}"
    out.mkdir(parents=True, exist_ok=True)
    coverage, summary, files = [], [], []
    counts = dict(cache=0, download=0)
    credentials = load_alpaca_credentials(ROOT)
    with requests.Session() as client:
        client.headers.update({**credentials.headers, "Accept": "application/json"})
        for i, symbol in enumerate(symbols, 1):
            print(f"[{i}/{len(symbols)}] {symbol}", flush=True)
            rows, cov = [], []
            for days in blocks:
                obj, origin = get_block(client, symbol, days, grids, analysis_start)
                counts[origin] += 1
                for d in days:
                    data = obj["sessions"][d]
                    c = inspect_day(symbol, d, data, grids[d], analysis_start)
                    cov.append(c)
                    if c["status"] == "COMPLETE":
                        rows.extend([symbol, d, c["phase"], *row] for row in data)
                print(f"  {days[0]} a {days[-1]}: {origin}", flush=True)
            dest = out / "candles" / f"{symbol}.csv"
            write_csv(dest, ("symbol", "session", "phase", *FIELDS), rows)
            files.append(dest)
            coverage.extend(cov)
            analysis = [c for c in cov if c["phase"] == "analysis"]
            summary.append(dict(symbol=symbol, sessions=len(analysis),
                                complete=sum(c["status"] == "COMPLETE" for c in analysis),
                                incomplete=sum(c["status"] == "INCOMPLETE" for c in analysis),
                                no_bars=sum(c["status"] == "NO_BARS" for c in analysis),
                                warmup_complete=sum(c["phase"] == "warmup" and c["status"] == "COMPLETE" for c in cov),
                                exported_bars=len(rows)))
            print(f"  Pregoes completos: {summary[-1]['complete']}/{len(analysis)}", flush=True)
    coverage_path = out / "coverage.csv"
    write_csv(coverage_path, COVERAGE_FIELDS, ([c[k] for k in COVERAGE_FIELDS] for c in coverage))
    summary_path = out / "summary.csv"
    summary_fields = tuple(summary[0])
    write_csv(summary_path, summary_fields, ([s[k] for k in summary_fields] for s in summary))
    files.extend((coverage_path, summary_path))
    manifest = out / "manifest.json"
    atomic_json(manifest, dict(schema=SCHEMA, source=SOURCE, calendar="XNYS",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        analysis_start=analysis_start, analysis_end=END_DATE, warmup_sessions=WARMUP_SESSIONS,
        first_collected_session=next(iter(grids)), symbols=list(symbols),
        official_universe_size=len(official), is_full_universe=symbols == official,
        session_policy="complete_exchange_sessions_only", timestamp_semantics="bar_open_utc",
        analysis_sessions=sum(d >= analysis_start for d in grids),
        acquisition_blocks=counts, retry_incomplete=RETRY_INCOMPLETE,
        complete_analysis_asset_sessions=sum(s["complete"] for s in summary),
        expected_analysis_asset_sessions=len(symbols)*sum(d >= analysis_start for d in grids),
        notes=["NO_BARS means no regular-session bars returned; not proof of no trades.",
               "Raw unadjusted prices; corporate actions need separate treatment across sessions.",
               "Incomplete sessions preserved only in local cache and coverage, never imputed.",
               "OHLCV does not provide bid-ask spread or verified execution fills."],
        files={p.relative_to(out).as_posix(): sha256(p) for p in files}))
    files.append(manifest)
    package = out / "pacote_universo_intraday_sip.zip"
    tmp = package.with_name(package.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(out).as_posix())
    tmp.replace(package)
    print(f"\nConcluido: {package}", flush=True)
    print(f"Pregoes completos ativo/data: {sum(s['complete'] for s in summary)}", flush=True)
    return package


def self_test():
    grids, start = calendar_grid("2026-11-25", "2026-11-27", 1)
    assert len(grids["2026-11-25"]) == 78
    assert "2026-11-26" not in grids
    assert len(grids["2026-11-27"]) == 42
    day = "2026-11-27"
    grid = grids[day]
    bars = [dict(t=at.isoformat(), o=1.12345678, h=1.2, l=1.1, c=1.15, v=100)
            for at in grid]
    def fake(_, params):
        if "page_token" not in params:
            return dict(bars={"CAPR": bars[:20]}, next_page_token="second")
        return dict(bars={"CAPR": bars[20:]}, next_page_token=None)
    obj = collect_block(None, "CAPR", [day], grids, fetch=fake)
    rows = obj["sessions"][day]
    assert obj["pages"] == 2 and len(rows) == 42
    assert rows[0][1] == 1.12345678
    assert inspect_day("CAPR", day, rows, grid, start)["status"] == "COMPLETE"
    assert inspect_day("CAPR", day, rows[:-1], grid, start)["status"] == "INCOMPLETE"
    assert inspect_day("CAPR", day, [], grid, start)["status"] == "NO_BARS"
    print("OK: calendario, feriado, pregao reduzido, paginacao, precisao e cobertura.")


# %% Executar
if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        run()
