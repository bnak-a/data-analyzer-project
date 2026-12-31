from engine import *; from analysis.verdict import score
st,cut,vol,dd=load(range(2016,2027)); m=st['5m'].market(); s=clean_strategy(TESTERS['breakout']['strategy'],TIMEFRAMES['5m']); tr=run(s,m,TIMEFRAMES['5m']); ms=m.settled(s)
sg=np.broadcast_to(tr.signs('both'),tr.row.shape); d=(np.cumsum(st['5m'].new_day)-1)[tr.buy]; g=100*sg*(ms.fill[0,tr.sell]/ms.fill[0,tr.buy]-1); k=dd[d]>=pd.Timestamp('2017-01-01'); d,g,sg=d[k],g[k],sg[k]
for c in(.005,.01,.02,.03):
    n=g-c; e=np.cumprod(1+np.bincount(d,n,minlength=len(dd))/100); q=score(n,d); y=len(np.unique(dd[k[:0]] if 0 else dd[dd>=pd.Timestamp('2017-01-01')]))/252
    r=np.bincount(d,n,minlength=len(dd))[dd>=pd.Timestamp('2017-01-01')]; print(f"cost {c}%: n={len(n)} {n.mean():+.4f}% t={q.t:.2f} CAGR {100*(e[-1]**(1/y)-1):.1f}% worst fall {100*(e/np.maximum.accumulate(e)-1).min():.0f}% sharpe {r.mean()/r.std()*252**.5:.2f} years up", [(int(a),round(float(n[dd[d].year==a].sum()),1)) for a in range(2017,2027)])
print('long',g[sg>0].mean(),(sg>0).sum(),'short',g[sg<0].mean(),(sg<0).sum()); c=st['1d'].close; a=dd.searchsorted(pd.Timestamp('2017-01-01')); y=(len(dd)-a)/252; print('hold CAGR',100*((c[-1]/c[a-1])**(1/y)-1),'worst',100*(c[a:]/np.maximum.accumulate(c[a:])-1).min())
