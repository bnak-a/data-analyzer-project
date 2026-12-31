"""QQQ 5-minute bars from Alpaca (all exchanges), regular hours, by year, up to a last day. 2026 is fetched only by the exam."""
import sys,numpy as np,pandas as pd
from al import get
def year(y):
    rows,tok=[],{}
    while True:
        r=get('/v2/stocks/bars',symbols='QQQ',timeframe='5Min',start=f'{y}-01-01',end='2026-12-31T21:30:00Z' if y==2026 else f'{y}-12-31T23:00:00Z',limit=10000,adjustment='split',feed='sip',**tok)
        rows+=r['bars'].get('QQQ',[])
        if not r.get('next_page_token'): break
        tok={'page_token':r['next_page_token']}
    d=pd.DataFrame(rows); t=pd.to_datetime(d.t,utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    d.index=t; m=t.dt.hour*60+t.dt.minute; d=d[((m>=570)&(m<960)).to_numpy()]
    d[['o','h','l','c','v']].to_pickle(f'qqq5_{y}.pkl'); print(y,len(d),d.index.normalize().nunique(),flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(5) as p: list(p.map(year,map(int,sys.argv[1:])))
