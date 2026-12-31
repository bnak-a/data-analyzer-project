import sys,os,pickle; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2])); os.environ['BAR_MINUTES']='5'
import numpy as np,pandas as pd
from analysis.better import variations
from analysis.options import *
from analysis import options as O
from analysis.verdict import Stock,luck_paths
from trading.nasdaq_options import TESTERS,expiry_days,most_days
from trading.rules import TIMEFRAMES,Market,clean_strategy,run
from tape import expiries
S5=None
def load(years):
    """The 5-minute stock, and where its hours and days end."""
    q=pd.concat([pd.read_pickle(f'qqq5_{y}.pkl') for y in years]); end=q.index+pd.Timedelta(minutes=5)
    s=Stock.from_series('QQQ',TIMEFRAMES['5m'],pd.Series(q.c.to_numpy(),end),pd.Series(q.o.to_numpy(),end))
    day=s.index.normalize(); last=np.append(s.new_day[1:],True)
    cut={'5m':np.arange(len(end)),'1h':np.flatnonzero(((s.index.hour*60+s.index.minute-570)%60==0)|last),'1d':np.flatnonzero(last)}
    vx=pd.read_pickle(os.environ.get('VXN','vxn.pkl'))/100; dd=day[cut['1d']]
    v1=vx.reindex(dd,method='ffill').to_numpy(); vprev=pd.Series(v1,dd).shift(1).bfill()
    vol={'1d':v1,'5m':vprev.reindex(day).to_numpy()}; vol['1h']=vol['5m'][cut['1h']]
    stocks={'5m':s}
    first=np.flatnonzero(s.new_day)
    for k in('1h','1d'):
        i=cut[k]; st=np.r_[0,i[:-1]+1]; ix=s.index[i] if k=='1h' else dd
        stocks[k]=Stock.from_series('QQQ',TIMEFRAMES[k],pd.Series(s.close[i],ix),pd.Series(s.open[st],ix))
    return stocks,cut,vol,dd
def markets(m5,cut,stocks):
    return {k:Market(m5.close[:,i],m5.fill[:,i],stocks[k].new_day,np.asarray(stocks[k].market().clock)) for k,i in cut.items()}
def pool():
    out=[]
    for key,t in TESTERS.items():
        tf=TIMEFRAMES[t['timeframe']]; s=clean_strategy(t['strategy'],tf)
        out+=[(key,'as it is',s)]+[(key,a,b) for a,b in variations(s,tf)]
    return out
class Tape:
    """Real option prices. Value at a bar's end: the last trade in the 30 minutes before. Price to deal at: the next trade."""
    def __init__(self,files,days):
        self.T={}
        for f in files:
            for s,x in pickle.load(open(f,'rb')).items():
                if s in self.T: x=tuple(np.concatenate([a,b]) for a,b in zip(self.T[s],x)); o=np.unique(x[0],return_index=True)[1]; x=tuple(a[o] for a in x)
                self.T[s]=x
        self.days=days
    def at(self,s,t,deal,wait=30):
        x=self.T.get(s)
        if x is None: return np.nan
        if deal:
            i=np.searchsorted(x[0],t); return x[1][i] if i<len(x[0]) and x[0][i]-t<=wait else np.nan
        i=np.searchsorted(x[0],t-5,side='right')-1; return x[2][i] if i>=0 and t-5-x[0][i]<=30 else np.nan
def sym(e,k,call): return f"QQQ{e:%y%m%d}{'C' if call else 'P'}{int(k)*1000:08d}"
def real_trades(stock,vol,strategy,key,tape,first):
    """option_trades for the real history from day `first`, at real option prices. nan where the tape has none to buy."""
    t=TESTERS[key]; spread=t.get('spread'); most=most_days(key); dte=expiry_days(key); tf=stock.tf; s=clean_strategy(strategy,tf); m=stock.market()
    tr=run(s,m,tf); sign=np.broadcast_to(np.asarray(tr.signs(s['side']),float),tr.row.shape); m=m.settled(s)
    ok=np.isfinite(vol[tr.buy]); buy,sell,sign=tr.buy[ok],tr.sell[ok],sign[ok]; sell=np.minimum(sell,buy+most*tf.day_bars)
    closes,fills=O._clocks(stock)
    if s['exit']['end_of_day']=='close': fills=np.where(m._last(1),closes,fills)
    exits=O.NO_STOP if spread else EXITS; net=np.full((len(buy),len(exits)),np.nan); prem=np.full(len(buy),np.nan); f0=first.value/6e10 if first.unit=='ns' else first.timestamp()/60
    px=m.fill[0]; C=m.close[0]
    for n,(b,e,g) in enumerate(zip(buy,sell,sign)):
        if fills[b]<f0: continue
        day=pd.Timestamp(int(fills[b]),unit='m').normalize(); e7,e30=expiries(day,tape.days); ex=e30 if dte==30 else e7
        if spread:
            hi,lo=O.spread_strikes(px[b],vol[b],dte,spread); K=[(round(hi),False),(round(lo),False)]
        else: K=[(round(px[b]),g>0)]
        S=[sym(ex,k,c) for k,c in K]
        def val(t,deal,und):
            p=[tape.at(x,t,deal,120 if dte==30 else 30) for x in S]
            return (p[0],cost_of(p[0],und)) if not spread else (K[0][0]-K[1][0]-(p[0]-p[1]),cost_of(p[0],und)+cost_of(p[1],und))
        v,fee=val(fills[b],True,px[b]); paid=v+fee
        if not np.isfinite(paid) or paid<=0: continue
        prem[n]=v; done=np.zeros(len(exits),bool); lastv=v
        for b2 in range(b+1,e+1):
            v,fee=val(closes[b2],False,C[b2]); v=lastv if not np.isfinite(v) else v; fee=cost_of(v,C[b2]) if not np.isfinite(fee) else fee; lastv=v
            gain=100*((v-fee)/paid-1); w=None
            for j,(st,tg) in enumerate(exits):
                if done[j] or not(b2==e or gain<=-st or (tg and gain>=tg)): continue
                if w is None:
                    w,f2=val(fills[b2],True,px[b2]) if fills[b2]!=closes[b2] or not tf.intraday else val(fills[b2]-0,False,px[b2])
                    if not np.isfinite(w): w,f2=v,fee
                net[n,j]=100*(max(w-f2,0)/paid-1); done[j]=True
            if done.all(): break
    return O.OptionTrades(np.zeros(len(buy),int),buy,sign,net),prem
