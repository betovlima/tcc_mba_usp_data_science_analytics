"""Triagem diaria de candidatos semelhantes a CAPR. Nao envia ordens."""
import argparse, csv, json, math, os, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from statistics import median
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--feed", choices=["iex","sip"], default="iex")
    p.add_argument("--environment", choices=["auto","live","paper"], default="auto")
    a = p.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        p.error("Credenciais Alpaca ausentes no .env")
    headers = {"APCA-API-KEY-ID":key.strip(),"APCA-API-SECRET-KEY":secret.strip()}
    def get(url, params):
        for attempt in range(6):
            try:
                with urlopen(Request(url+"?"+urlencode(params),headers=headers),timeout=60) as r:
                    return json.load(r)
            except HTTPError as e:
                if e.code not in (429,500,502,503,504) or attempt==5:
                    raise
                time.sleep(2**attempt)
    endpoints = {"live":"https://api.alpaca.markets","paper":"https://paper-api.alpaca.markets"}
    environments = ["live","paper"] if a.environment=="auto" else [a.environment]
    for env in environments:
        try:
            assets = get(endpoints[env]+"/v2/assets",{"status":"active","asset_class":"us_equity"})
            print(f"Alpaca: ambiente {env} autenticado",flush=True)
            break
        except HTTPError as e:
            if e.code != 401:
                raise
            print(f"Alpaca: ambiente {env} retornou 401",flush=True)
    else:
        p.error("Credenciais recusadas nos ambientes selecionados. Confira o par de chaves Alpaca no .env; chaves de market data ou OAuth podem nao autorizar /v2/assets.")
    symbols = sorted({x["symbol"] for x in assets if x.get("tradable") and x.get("exchange") in ("NASDAQ","NYSE","AMEX","ARCA","BATS")})
    if "CAPR" not in symbols:
        raise RuntimeError("CAPR ausente do universo negociavel")
    bars = {}
    for i in range(0,len(symbols),100):
        params = dict(symbols=",".join(symbols[i:i+100]),timeframe="1Day",start=a.start,end=a.end,feed=a.feed,adjustment="raw",limit=10000)
        while True:
            result = get("https://data.alpaca.markets/v2/stocks/bars",params)
            for s, rows in (result.get("bars") or {}).items():
                bars.setdefault(s,[]).extend(rows)
            token = result.get("next_page_token")
            if not token: break
            params["page_token"]=token
        print(f"{min(i+100,len(symbols))}/{len(symbols)}",flush=True)
        time.sleep(.4)
    def features(rows):
        rows=sorted(rows,key=lambda r:r["t"])
        rows=[r for r in rows if min(r["o"],r["h"],r["l"],r["c"])>0]
        if len(rows)<10: return None
        returns=[math.log(y["c"]/x["c"]) for x,y in zip(rows,rows[1:])]
        return dict(sessions=len(rows),price=median(r["c"] for r in rows),amplitude=median(math.log(r["h"]/r["l"]) for r in rows),volatility=math.sqrt(sum(x*x for x in returns)/len(returns)),intraday=median(abs(math.log(r["c"]/r["o"])) for r in rows),dollar_volume=median(r["v"]*r.get("vw",r["c"]) for r in rows))
    ref=features(bars.get("CAPR",[]))
    if not ref: raise RuntimeError("Historico CAPR insuficiente")
    fields=["amplitude","volatility","intraday"]
    ranked=[]
    for s,rows in bars.items():
        f=features(rows)
        if not f or f["sessions"]<ref["sessions"]*.9: continue
        distance=math.sqrt(sum(math.log((f[k]+1e-8)/(ref[k]+1e-8))**2 for k in fields)/len(fields))
        ranked.append(dict(symbol=s,distance=distance,**f))
    ranked.sort(key=lambda r:r["distance"])
    out=ROOT/"output"/"capr_discovery"/f"{a.start}_{a.end}_{a.feed}"
    out.mkdir(parents=True,exist_ok=True)
    with (out/"ranking.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(ranked[0]));w.writeheader();w.writerows(ranked)
    candidates=[r["symbol"] for r in ranked if r["symbol"]!="CAPR"][:a.top]
    (out/"candidates.txt").write_text("\n".join(candidates)+"\n")
    (out/"manifest.json").write_text(json.dumps(dict(reference=ref,feed=a.feed,start=a.start,end=a.end,universe=len(symbols),ranked=len(ranked),candidates=candidates,selection="daily similarity only; current active universe, survivorship bias"),indent=2))
    print(out)

if __name__=="__main__":
    main()
