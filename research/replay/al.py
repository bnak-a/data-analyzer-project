"""Past prices from Alpaca. Uses the keys saved by broker_setup.py. It only reads prices."""
import sys,json,time,urllib.request,urllib.parse,urllib.error
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from trading.broker import Alpaca
H=getattr(Alpaca.from_file(),"_headers",{"APCA-API-KEY-ID":"in the proxy","APCA-API-SECRET-KEY":"in the proxy"})
def get(path,**q):
    u="https://data.alpaca.markets"+path+"?"+urllib.parse.urlencode(q)
    for k in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=40))
        except urllib.error.HTTPError as e:
            if e.code!=429: raise RuntimeError(f"{e.code} {e.read()[:200]} {u}")
            time.sleep(5*(k+1))
