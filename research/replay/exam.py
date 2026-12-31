import learn; from learn import *
from analysis.verdict import score
os.environ['VXN']='vxn26.pkl'
st,cut,vol,dd=load(range(2016,2027)); D=len(dd); M=markets(st['5m'].market(),cut,st); do=dayofs(st,cut,D); X=situation(st['1d'].close,st['1d'].open,vol['1d']); s5=st['5m']
start=dd.searchsorted(pd.Timestamp('2026-01-01')); print(dd[start],dd[-1],D-start,'days')
ov=option_vol(M['5m'],vol['5m'][None],vol['1d'][None],s5.new_day,s5.clock,cut); B=book_of(st,M,ov,do)
tape=Tape(['tape_202402_202406.pkl','tape_202407_202506.pkl','tape_202507_202512.pkl','tape_202601_202606.pkl','tape_202607_202612.pkl'],dd); f=pd.Timestamp('2024-02-01'); c=dd.searchsorted(f); R=[]
for (key,name,s),b in zip(pool(),B):
    tf=TESTERS[key]['timeframe']; rt,_=real_trades(st[tf],vol[tf],s,key,tape,f); net=b[5].copy(); l=b[4]>=c; net[l]=rt.net[l]; R.append((b[0],b[1],b[2],b[4],net))
pickle.dump((R,dd,X),open('book26.pkl','wb'))
r=replay(R,X,D,start)
for m,t in r.items(): print('A options',m,{k:round(v,2) for k,v in summary(t).items()})
pickle.dump(r,open('exam_opt.pkl','wb'))
for x in R:
    if x[1]=='as it is':
        j=0 if x[4].shape[1]==1 else 8; k=(x[3]>=start)&np.isfinite(x[4][:,j]); 
        if k.sum()>2: q=score(x[4][k,j],x[3][k]); print(f"   {x[0]:15} n={k.sum()} {x[4][k,j].mean():+.2f}% t={q.t:+.2f}")
import luck_sh as L
L.st,L.cut,L.D,L.do,L.start=st,cut,D,do,start
T,M1=L.trades(st['5m'].market())
for (key,name,s),(row,d,net) in zip(L.P,T):
    if name=='as it is':
        k=d>=start; n=net[k]-.005; q=score(n,d[k]); print(('B ' if key=='breakout' else '  ')+f"shares {key:15} n={k.sum()} {n.mean():+.3f}% t={q.t:+.2f} sum {n.sum():+.1f}%")
z=L.stats(T,M1,0); print('C',{k:round(z[k],3) for k in z if '0.005' in k}); print('QQQ itself 2026',round(100*(st['1d'].close[-1]/st['1d'].close[start-1]-1),1))
