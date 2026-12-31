"""The same replay on QQQ shares: no option prices to model, so this shows whether the signals themselves know anything."""
import learn; from learn import *; from analysis.verdict import trade_profits
st,cut,vol,dd=load(range(2016,2026)); D=len(dd); M=markets(st['5m'].market(),cut,st); do=dayofs(st,cut,D)
X=situation(st['1d'].close,st['1d'].open,vol['1d']); start=dd.searchsorted(pd.Timestamp('2017-01-01')); B=[]
for key,name,s in pool():
    tf=TESTERS[key]['timeframe']; m=M[tf]; tr=run(s,m,TIMEFRAMES[tf]); sg=np.broadcast_to(np.asarray(tr.signs(s['side']),float),tr.row.shape); ms=m.settled(s)
    k=TIMEFRAMES[tf].day_bars*most_days(key); se=np.minimum(tr.sell,tr.buy+k); net=100*sg*(ms.fill[0,se]/ms.fill[0,tr.buy]-1)
    B.append((key,name,LAG[tf] if s['exit']['end_of_day'] else 18 if tf=='1d' else 12,do[tf][tr.buy],net[:,None]))
print('gross % per trade on shares, 2017-25, rules as they are'); 
for b in B:
    if b[1]=='as it is':
        k=b[3]>=start; sc=score(b[4][k,0],b[3][k]); print(f"  {b[0]:15} n={k.sum():5} {b[4][k].mean():+.3f}% t={sc.t:+.2f}")
learn.SIZE1=np.array([.2])
for cost in(0,.02):
    r=replay([b[:4]+(b[4]-cost,) for b in B],X,D,start)
    for m in MODES: z=summary(r[m]); print('cost',cost,m,{k:round(z[k],3) for k in('n','net','t','win')})
