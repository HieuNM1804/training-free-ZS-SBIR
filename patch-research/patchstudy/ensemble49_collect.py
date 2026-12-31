from send import run,R
import sys, csv, base64,zlib,hashlib,time,json

def read(code):
    for i in range(4):
        try:
            msg=run(code,'Ensemble progress')
            if msg.strip():return msg
        except AssertionError as e:
            if 'busy' not in str(e):raise
        time.sleep(2)
    raise TimeoutError('notebook')

if __name__=='__main__':
    src=(R/'ensemble49_stats.py').read_text(encoding='utf-8-sig').replace("print('DATA49',json.dumps(rows,allow_nan=False))", """import base64,zlib
    global _ensemble_out
    _ensemble_out=base64.b64encode(zlib.compress(json.dumps(rows,allow_nan=False).encode())).decode()
    print('DATA49',len(_ensemble_out),hashlib.sha256(_ensemble_out.encode()).hexdigest())""")
    for attempt in range(25):
        msg=read(src);print(msg[-1250:],flush=True)
        if 'DATA49' in msg:break
        if 'Traceback' in msg or '--check' in sys.argv:sys.exit(1)
        time.sleep(12)
    assert 'DATA49' in msg
    n,sha=msg.rsplit('DATA49',1)[1].split()[:2]
    chunks=[]
    for i in range(0,int(n),2000):
        raw=read(f'print("PART{i}",_ensemble_out[{i}:{i+2000}])')
        block=raw.rsplit(f'PART{i} ',1)[1].split()[0]
        assert len(block)==min(int(n)-i,2000)
        chunks.append(block)
    buf=''.join(chunks)
    assert hashlib.sha256(buf.encode()).hexdigest()==sha
    rows=json.loads(zlib.decompress(base64.b64decode(buf)))
    assert len(rows)==44 and len({(v[0],v[3]) for v in rows})==44
    header='split queries classes method mAP precision delta lo95 hi95 gain10_pct drop10_pct gain loss sha256'.split()
    assert all(len(r)==len(header) and abs(r[6]-r[11]-r[12])<1.e-6 for r in rows)
    with (R/'ensemble49.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
    for r in rows:print(r[0],r[3],*(round(x,3) for x in r[4:13]))
