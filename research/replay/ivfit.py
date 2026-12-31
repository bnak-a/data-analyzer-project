"""How real 7- and 30-day option volatility followed VXN and the day's move, Feb 2024 to Dec 2025. QR regression."""
from engine import *; from analysis.options_desk import implied_vol,NoQuotes
from regression import fit_ols
st,cut,vol,dd=load(range(2023,2026)); s=st['5m']; tape=Tape(['tape_202402_202406.pkl','tape_202407_202506.pkl','tape_202507_202512.pkl'],dd)
day=np.cumsum(s.new_day)-1; first=np.flatnonzero(s.new_day); pc=np.r_[np.nan,s.close[first[1:]-1]]; mins=s.index.hour*60+s.index.minute
rows=[]
for i in range(0,len(s.index),1):
    d=dd[day[i]]
    if d<pd.Timestamp('2024-02-01') or (mins[i]-575)%30: continue
    e7,e30=expiries(d,dd); t=int(s.index[i].timestamp()//60); S=s.close[i]; k=round(S)
    for lab,e in(('7',e7),('30',e30)):
        if lab=='30' and mins[i]!=575: continue
        iv=[]
        for c in(True,False):
            p=tape.at(sym(e,k,c),t,False)
            if np.isfinite(p):
                try: iv.append(implied_vol(p,S,k,((e+pd.Timedelta(hours=16))-s.index[i]).total_seconds()/31536000,c))
                except NoQuotes: pass
        if len(iv)==2:
            r=np.log(S/pc[day[i]]); rows.append((lab,d,mins[i],np.mean(iv),vol['5m'][i],r))
R=pd.DataFrame(rows,columns='w d m iv v r'.split()); print(R.groupby('w').size())
for w,g in R.groupby('w'):
    tm=(g.m-570)/390
    X=np.column_stack([np.ones(len(g)),np.log(g.v),100*g.r,100*g.r.abs(),tm]); X=X if w=='7' else X[:,:4]; f=fit_ols(X,np.log(g.iv).to_numpy(),names=('c','logv','r','absr','time')[:X.shape[1]]); print(w,np.round(np.asarray(f.beta),4),'R2',round(f.rsquared,3),'median iv/vxn',round(float((g.iv/g.v).median()),3))
    e=np.log(g.iv/g.v); print('  naive rmse',round(float(np.sqrt((e**2).mean())),3),'model rmse',round(float(np.std(np.asarray(f.resid))),3)); pickle.dump(np.asarray(f.beta),open(f'iv{w}.pkl','wb'))
