"""Run with the installed service idle. Only connects to local port 8877.
Usage: python3 tests/check.py [--xr]  (Node.js 20+ needed for the skin tests)
"""
import base64,hashlib,http.client,json,math,os,re,shutil,statistics,struct,subprocess,sys,tempfile,time
from pathlib import Path
origin='http://127.0.0.1:8877'
headers={'Origin':origin,'Content-Type':'application/json'}
def send(method,route,payload=None,expected=200):
    conn=http.client.HTTPConnection('127.0.0.1',8877,timeout=8)
    try:
                    conn.request(method,route,json.dumps(payload) if payload else None,headers)
                    resp=conn.getresponse()
                    assert resp.status==expected,(resp.status,route)
                    return resp.read()
    finally:
                    conn.close()

def run(out):
    raw=send('GET','/').decode()
    key=re.search('const SOMA_TOKEN="([0-9a-f]{48})"',raw)[1]
    send('GET','/app/server.py',expected=404)
    data={'event':'wave','distance':220,'pose':None}
    send('POST','/infer',data,403)
    headers['X-Soma-Key']=key
    send('POST','/infer',dict(data,id=6),400)
    send('POST','/preview',{'id':3},400)
    send('POST','/infer',dict(data,event='halt'),400)
    send('POST','/infer',dict(data,event='rally'),400)
    rows=[]
    def stream(payload):
        preview='id' in payload
        conn=http.client.HTTPConnection('127.0.0.1',8877,timeout=8)
        mark=time.monotonic()
        conn.request('POST','/preview' if preview else '/infer',json.dumps(payload),headers)
        raw=conn.getresponse()
        assert raw.status==200 and raw.getheader('Content-Type')=='application/x-ndjson',raw.status
        buf=bytearray()
        meta=json.loads(raw.readline())
        if meta['type']!='start':raise RuntimeError(meta)
        for line in raw:
            d=json.loads(line)
            if d['type']=='frames':
                assert d['first']==len(buf)//292
                buf.extend(base64.b64decode(d['data'],validate=True))
                if len(buf)==8*292:meta['initialMs']=(time.monotonic()-mark)*1000
            else:
                assert d['type']=='end',d
                meta['stats']=d['stats']
        meta['httpMs']=(time.monotonic()-mark)*1000
        conn.close()
        assert len(buf)==299*292 and meta['initialMs']<1000 and 0<=meta['modelMs']<1000
        assert meta['event']==payload.get('event','preview') and meta['mode']==('preview' if preview else 'qwen')
        assert (meta['id']==payload['id'] and not meta['modelMs']) if preview else (meta['modelMs']>0)
        m=meta['stats']
        assert m['complete'] and m['frames']==299 and m['returned'] and m['standing_frames']==76 and not m['failure']
        assert m['action']==meta['id'] and m['head_ms']<=20 and m['step_ms']<=25 and m['control_ms']<=20 and m['terminal_ms']<6100
        assert m['main_contacts']==m['hand_contacts']==0
        for frame in struct.iter_unpack('<73f',buf):
            assert all(math.isfinite(a) for a in frame)
            assert all(abs(math.hypot(*frame[j:j+4])-1)<.0001 for j in range(0,72,4))
        meta['sha256']=hashlib.sha256(buf).hexdigest()
        if preview:
            (out/('action%02d.bin'%payload['id'])).write_bytes(buf)
        rows.append(meta)
        print(meta['event'],meta['id'],round(meta['modelMs'],1),round(meta['initialMs'],1),round(meta['httpMs'],1))
        (out/'requests.json').write_text(json.dumps(rows,indent=1))
    labels=json.JSONDecoder().raw_decode(raw.split("const DATA=",1)[1])[0]["labels"]
    scenarios=json.JSONDecoder().raw_decode(raw.split('const DATA=',1)[1])[0]['scenes']
    assert len(labels)==len(scenarios)==30
    for ev in ('wave','hand','bow','welcome','approach',*scenarios.keys()):
        stream({'event':ev,'pose':None,'distance':220})
    for action in labels:stream({'id':int(action)})
    assert len({r['sha256'] for r in rows if r['mode']=='preview'})==30
    choices={r['id'] for r in rows if r['mode']=='qwen'}
    print('unique selections',len(choices),choices,'ms median',statistics.median(r['initialMs'] for r in rows[:35]))
    if shutil.which('node'):
        page=out/'page.html'
        page.write_text(raw.replace(key,''),encoding='utf8')
        env2=dict(os.environ,SOMA_TOKEN=key)
        node=shutil.which('node')
        subprocess.run([node,str(Path(__file__).resolve().parent/'stream.cjs'),str(page),str(out)],cwd=out,check=True,timeout=25)
        for test,args in [('passing.cjs',[]),('footwork.cjs',[str(out/'action22.bin')]),
                          ('rally.cjs',[]),('rally-rig.cjs',[]),('follow.cjs',[])]:
            subprocess.run([node,str(Path(__file__).resolve().parent/test),str(page),*args],cwd=out,check=True,timeout=30)
        if '--xr' in sys.argv:
            subprocess.run([node,str(Path(__file__).resolve().parent/'live-pass.cjs'),str(page)],cwd=out,env=env2,check=True,timeout=40)
            subprocess.run([node,str(Path(__file__).resolve().parent/'sim.cjs'),'http://127.0.0.1:8877',str(out),str(page)],cwd=out,env=env2,check=True,timeout=150)
    elif '--xr' in sys.argv:
                    raise RuntimeError('Node.js is required for --xr')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix="dusk-check-") as folder:
                    run(Path(folder))
