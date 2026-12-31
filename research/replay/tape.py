"""Real option prices: 5-minute bars of the options the desk could have bought each day. python tape.py FIRST LAST"""
import sys,pickle,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from al import get
def expiries(day,days):
    a=day+pd.Timedelta(days=7); i=days.searchsorted(a); e7=days[i] if i<len(days) else a+pd.offsets.BDay(0)
    b=day+pd.Timedelta(days=30); f=b+pd.Timedelta(days=(4-b.weekday())%7)
    if f<=days[-1] and f not in days: f-=pd.Timedelta(days=1)
    return e7,f
def sym(e,k,call): return f"QQQ{e:%y%m%d}{'C' if call else 'P'}{int(round(k))*1000:08d}"
def fetch(symbols,a,b):
    out,tok={}, {}
    while True:
        r=get('/v1beta1/options/bars',symbols=','.join(symbols),timeframe='5Min',start=f'{a:%Y-%m-%d}',end=min(f'{b:%Y-%m-%d}T23:00:00Z','2026-12-31T21:30:00Z'),limit=10000,**tok)
        for s,x in (r['bars'] or {}).items(): out.setdefault(s,[]).extend((z['t'],z['o'],z['c']) for z in x)
        if not r.get('next_page_token'): return out
        tok={'page_token':r['next_page_token']}
def one(day,lo,hi,op,vol,days):
    e7,e30=expiries(day,days); i=days.searchsorted(day)
    near=[sym(e7,k,c) for k in range(int(np.floor(lo)),int(np.ceil(hi))+1) for c in(True,False)]
    out={}
    for j in range(0,len(near),90): out|=fetch(near[j:j+90],day,days[min(i+2,len(days)-1)])
    mv=vol*np.sqrt(((e30-day).days)/365); k=round(op)
    swing=[sym(e30,k+d,c) for d in(-1,0,1) for c in(True,False)]+[sym(e30,round(op*np.exp(-x*mv))+d,False) for x in(.5,1.5) for d in(-1,0,1)]
    out|=fetch(sorted(set(swing)),day,days[min(i+16,len(days)-1)])
    return day,out
if __name__=='__main__':
    first,last=map(pd.Timestamp,sys.argv[1:3])
    q=pd.concat([pd.read_pickle(f'qqq5_{y}.pkl') for y in range(first.year,last.year+1)])
    g=q.groupby(q.index.normalize()); d=pd.DataFrame({'lo':g.c.min().combine(g.o.min(),min),'hi':g.c.max().combine(g.o.max(),max),'op':g.o.first()})
    vx=pd.read_pickle(__import__('os').environ.get('VXN','vxn.pkl')); v=(vx.reindex(d.index,method='ffill').shift(1).bfill()/100)
    days=d.index; todo=[x for x in days if first<=x<=last]
    with ThreadPoolExecutor(6) as p: r=list(p.map(lambda x:one(x,d.lo[x],d.hi[x],d.op[x],v[x],days),todo))
    T={}
    for _,o in r:
        for s,x in o.items(): T.setdefault(s,{}).update({t:(a,b) for t,a,b in x})
    F={}
    for s,x in T.items():
        t=pd.to_datetime(list(x),utc=True).tz_convert('America/New_York').tz_localize(None).to_numpy().astype('datetime64[m]').astype(int); a=np.array(list(x.values())); o=np.argsort(t); F[s]=(t[o],a[o,0],a[o,1])
    pickle.dump(F,open(f'tape_{first:%Y%m}_{last:%Y%m}.pkl','wb')); print(len(todo),'days',len(F),'options',sum(len(x[0]) for x in F.values()),'bars')
