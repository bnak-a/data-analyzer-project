"""The share replay on no-edge markets: the same drift, volatility pattern and nights, but unpredictable. How often does luck do as well?"""
import learn,sys; from learn import *
learn.SIZE1=np.array([.2]); COSTS=(.005,.02)
st,cut,vol,dd=load(range(2016,2026)); D=len(dd); do=dayofs(st,cut,D); start=dd.searchsorted(pd.Timestamp('2017-01-01')); P=pool()
def trades(m5):
    M=markets(m5,cut,st); out=[]
    for key,name,s in P:
        tf=TESTERS[key]['timeframe']; m=M[tf]; tr=run(s,m,TIMEFRAMES[tf]); sg=np.broadcast_to(np.asarray(tr.signs(s['side']),float),tr.row.shape); ms=m.settled(s)
        se=np.minimum(tr.sell,tr.buy+TIMEFRAMES[tf].day_bars*most_days(key)); out.append((tr.row,do[tf][tr.buy],100*sg*(ms.fill[tr.row,se]/ms.fill[tr.row,tr.buy]-1)))
    return out,M['1d']
def stats(T,M1,i):
    vx=np.exp(np.nan_to_num(pd.Series(np.diff(np.log(M1.close[i]),prepend=np.nan)).rolling(21).std().bfill().to_numpy())) # a stand-in for the fear index
    op=np.r_[M1.close[i,0],M1.fill[i,:-1]]; X=situation(M1.close[i],op,vx); R={}
    for (key,name,s),(row,d,net) in zip(P,T):
        if name=='as it is':
            k=(row==i)&(d>=start); R[key]=score(net[k],d[k]).t; R[key+' net']=net[k].mean() if k.any() else np.nan
    for c in COSTS:
        bk=[(key,name,LAG[TESTERS[key]['timeframe']] if s['exit']['end_of_day'] else 18 if TESTERS[key]['timeframe']=='1d' else 12,d[row==i],net[row==i][:,None]-c) for (key,name,s),(row,d,net) in zip(P,T)]
        for m,tr in replay(bk,X,D,start).items(): z=summary(tr); R[f'{m} {c}']=z['t']; R[f'{m} {c} net']=z['net']
    return R
def job(seed):
    m=luck_paths(st['5m'],3,seed); T,M1=trades(m); return [stats(T,M1,i) for i in range(6)]
if __name__=='__main__':
    from multiprocessing import Pool; import time; t0=time.time()
    T,M1=trades(st['5m'].market()); real=stats(T,M1,0); print('real done',time.time()-t0,flush=True)
    n=int(sys.argv[1])
    with Pool(4) as p: L=[x for j in p.imap_unordered(job,range(1,n+1)) for x in j]
    pickle.dump((real,L),open('luck_sh.pkl','wb')); print(len(L),'paths',time.time()-t0)
    for k in real:
        if k.endswith('net'): continue
        l=np.array([x[k] for x in L]); l=l[np.isfinite(l)]; print(f"{k:22} t={real[k]:+.2f} net={real[k+' net']:+.3f}  luck: mean t {l.mean():+.2f}, net {np.nanmean([x[k+' net'] for x in L]):+.3f}, as good {(l>=real[k]).mean():.3f}")
