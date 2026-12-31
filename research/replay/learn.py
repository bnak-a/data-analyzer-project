"""The replay. Every Monday the program looks at how each version of each strategy would have done up to then, and picks what to
trade that week. All choices here were fixed before the first run:
  as it is   the program's own rules; only the stop and target follow past results (as the program does now)
  adjusts    per strategy, the version (rule change, stop, target) with the best record so far
  selective  the same, but a strategy only trades while its best version's record is clearly good (t above 2)
  residuals  the same as adjusts, but a QR regression of past results on the situation (fear index, night gap, 20-day trend) must
             forecast a gain for this very trade
Records count recent trades more (half as much after a year) and need 20 trades."""
from engine import *
from regression import fit_ols
from analysis.verdict import score
HALF,MIN,BAR=252,20,2.0
MODES=('as it is','adjusts','selective','residuals')
SIZE=np.array([min(RISK/s,O.MOST_PAID/100) for s,_ in EXITS]); SIZE1=np.array([min(RISK/100,O.MOST_PAID/100)])
def replay(book,X,D,start,row=0):
    """book: [(family, name, lag in days, days, nets)]. X (D,k): what is known in the morning of each day. Trades of days >= start."""
    out={m:[] for m in MODES}; fams={}
    for i,b in enumerate(book): fams.setdefault(b[0],[]).append(i)
    weeks=np.arange(start,D,5); w=0.5**(1/HALF)
    for fam,ids in fams.items():
        sz=SIZE1 if book[ids[0]][4].shape[1]==1 else SIZE
        cum=[]
        for i in ids:
            _,_,lag,d,net=book[i]; ok=np.isfinite(net).all(1); d,net=d[ok],net[ok]; g=sz*net/100
            wt=w**(-d.astype(float)+D); Z=np.zeros((1,g.shape[1]))
            cum.append((d,net,np.r_[0,np.cumsum(wt)],np.r_[0,np.cumsum(wt**2)],np.vstack([Z,np.cumsum(wt[:,None]*g,0)]),np.vstack([Z,np.cumsum(wt[:,None]*g*g,0)]),np.vstack([Z,np.cumsum(np.log1p(np.maximum(g,-.99)),0)]),lag))
        for a in weeks:
            b=min(a+5,D); best=(-9,0,0)
            for v,(d,net,W,W2,G,G2,L,lag) in enumerate(cum):
                k=np.searchsorted(d,a-lag)
                if v==0: j0=int(np.argmax(L[k])) if k else 0
                if k<MIN: continue
                mu=G[k]/W[k]; var=np.maximum(G2[k]/W[k]-mu**2,1e-12); t=mu/np.sqrt(var*W2[k]/W[k]**2); j=int(np.argmax(t))
                if t[j]>best[0]: best=(t[j],v,j)
            t,v,j=best if best[0]>-9 else (0,0,j0)
            def take(v,j):
                d,net=cum[v][0],cum[v][1]; s=slice(np.searchsorted(d,a),np.searchsorted(d,b)); return d[s],net[s,j]
            for m,(vv,jj) in {'as it is':(0,j0),'adjusts':(v,j)}.items():
                dd,x=take(vv,jj); out[m]+=[(q,y,sz[jj],fam,vv,jj) for q,y in zip(dd,x)]
            dd,x=take(v,j)
            if t>BAR: out['selective']+=[(q,y,sz[j],fam,v,j) for q,y in zip(dd,x)]
            d,net=cum[v][0],cum[v][1]; k=np.searchsorted(d,a-cum[v][7])
            if len(dd) and k>=60:
                A=np.column_stack([np.ones(k),X[d[:k]]]); good=np.isfinite(A).all(1); A[:,1:]-=0
                try: f=np.asarray(fit_ols(A[good],net[:k,j][good],names=tuple('c'+str(i) for i in range(A.shape[1]))).beta)
                except Exception: continue
                p=f[0]+X[dd]@f[1:]; out['residuals']+=[(q,y,sz[j],fam,v,j) for q,y,z in zip(dd,x,p) if z>0]
    return {m:sorted(v) for m,v in out.items()}
def summary(tr):
    if len(tr)<3: return dict(n=len(tr),net=0,t=np.nan,end=100000,win=0,dd=0)
    d=np.array([x[0] for x in tr]); y=np.array([x[1] for x in tr]); s=np.array([x[2] for x in tr]); sc=score(y,d)
    g=np.bincount(d-d.min(),weights=s*y/100); eq=np.cumprod(1+g); acc=score(100*s*y/100,d).t
    return dict(n=len(tr),net=float(y.mean()),t=float(sc.t),acct=float(acc),end=float(1e5*eq[-1]),win=float((y>0).mean()),dd=float((eq/np.maximum.accumulate(np.r_[1,eq])[1:]-1).min()))
def situation(close1,open1,vx):
    """Morning knowledge: yesterday's fear index, last night's gap, 20-day trend to yesterday."""
    n=len(close1); gap=np.full(n,np.nan); gap[1:]=100*np.log(open1[1:]/close1[:-1]); tr=np.full(n,np.nan); tr[21:]=100*np.log(close1[20:-1]/close1[:-21]); v=np.full(n,np.nan); v[1:]=np.log(vx[:-1])
    return np.column_stack([v,gap,tr])
LAG={'5m':2,'1h':3,'1d':18}
def book_of(st,m,vol,dayof,row=None):
    """Every version's trades. dayof maps a bar to the day it is dealt on."""
    B=[]
    for key,name,s in pool():
        tf=TESTERS[key]['timeframe']; tr=O.option_trades(st[tf],m[tf],vol[tf],s,expiry_days(key),TESTERS[key].get('spread'),most_days(key))
        B.append((key,name,LAG[tf] if s['exit']['end_of_day'] else 18 if tf=='1d' else 12,tr.row,dayof[tf][tr.bar],tr.net))
    return B
def dayofs(st,cut,D):
    s=st['5m']; d=np.cumsum(s.new_day)-1; nxt=np.minimum(np.append(d[1:],D-1),D-1)
    return {'5m':nxt*0+d,'1h':d[cut['1h']],'1d':np.minimum(np.arange(D)+1,D-1)}
B7=pickle.load(open('iv7.pkl','rb')); B30=pickle.load(open('iv30.pkl','rb'))
def option_vol(m5,vprev,vday,new_day,clock,cut,direction=True):
    """Option volatility at every bar, from the fear index, following how real 7- and 30-day options were priced in 2024-25.
    vprev (n,T): last evening's index. vday (n,D): each evening's. Without direction for comparisons with simulated paths."""
    C=m5.close; first=np.flatnonzero(new_day); d=np.cumsum(new_day)-1; pc=np.concatenate([C[:,:1],C[:,first[1:]-1]],1)
    r=100*np.log(C/pc[:,d]); tm=(clock-570)/390
    v7=np.exp(B7[0]+B7[1]*np.log(vprev)+(B7[2]*r if direction else 0)+B7[3]*np.abs(r)+B7[4]*tm)
    return {'5m':v7,'1h':v7[:,cut['1h']],'1d':np.exp(B30[0]+B30[1]*np.log(vday))}
