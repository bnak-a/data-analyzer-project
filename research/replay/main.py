from learn import *; import time,json
t0=time.time(); st,cut,vol,dd=load(range(2016,2026)); D=len(dd); M=markets(st['5m'].market(),cut,st); do=dayofs(st,cut,D)
X=situation(st['1d'].close,st['1d'].open,vol['1d'])
s5=st['5m']; ov=option_vol(M['5m'],vol['5m'][None],vol['1d'][None],s5.new_day,s5.clock,cut); B=book_of(st,M,ov,do); print(len(B),'versions',time.time()-t0,flush=True)
pickle.dump(B,open('book_model.pkl','wb'))
tape=Tape(['tape_202402_202406.pkl','tape_202407_202506.pkl','tape_202507_202512.pkl'],dd); f=pd.Timestamp('2024-02-01'); c=dd.searchsorted(f)
R=[]
for (key,name,s),b in zip(pool(),B):
    tf=TESTERS[key]['timeframe']; rt,_=real_trades(st[tf],vol[tf],s,key,tape,f); assert len(rt.bar)==len(b[3])
    net=b[5].copy(); late=b[4]>=c; net[late]=rt.net[late]; R.append(b[:5]+(net,))
pickle.dump(R,open('book_real.pkl','wb')); print('real',time.time()-t0,flush=True)
start=dd.searchsorted(pd.Timestamp('2017-01-01'))
strip=lambda B:[(b[0],b[1],b[2],b[4],b[5]) for b in B]
res={}
for nm,bk in(('modelled prices',B),('real prices from Feb 2024',R)):
    r=replay(strip(bk),X,D,start); res[nm]=r
    for m,tr in r.items():
        for lab,lo,hi in(('2017-25',start,D),('2017-23',start,c),('Feb24-25',c,D)):
            z=summary([x for x in tr if lo<=x[0]<hi]); print(f"{nm:26}{m:10}{lab:9}",{k:round(v,2) for k,v in z.items()},flush=True)
pickle.dump((res,dd),open('res.pkl','wb')); print(time.time()-t0)
