from strokegrid_status import remote,R
import numpy as np,time,json,hashlib,csv,base64,zlib

def status():
    out=remote("from pathlib import Path as _GStats\nprint('GRID_RUN',_GStats('/content/fp80_b32/patchstudy/strokegrid.log').read_text()[-900:])")
    print(out[-355:],flush=True)
    if 'Traceback' in out:raise RuntimeError(out)
    return out

def collect(j):
    code=(R/'strokegrid_stats.py').read_text(encoding='utf-8-sig')+'''
import zlib,base64
_sg=Path('/content/fp80_b32/patchstudy')
_sgu=summarize(_sg,'SPLIT')
_sgout=base64.b64encode(zlib.compress(json.dumps(_sgu,allow_nan=False).encode())).decode()
print('SG_RESULT',hashlib.sha256(_sgout.encode()).hexdigest(),_sgout)
'''.replace('SPLIT',j)
    v=remote(code,'Stroke correspondence metrics '+j)
    sha,data=v.rsplit('SG_RESULT ',1)[1].split()[:2];assert hashlib.sha256(data.encode()).hexdigest()==sha
    s=json.loads(zlib.decompress(base64.b64decode(data)))
    print(json.dumps(s,indent=2),flush=True)
    assert s['split']==j and abs(s['oracle']-[81.9304,83.8407][int(j)-1])<.02
    assert s['matched']['queries']<=s['visible']['queries']
    assert all(abs(s['matched'][i][0]-(s['matched']['right']-s['matched'][i[3:]]))<1e-8 for i in ['vs_cos','vs_wrong'])
    dest=R/('strokegrid_metrics_'+j+'.json');text=json.dumps(s,indent=2)+'\n'
    if dest.exists():assert dest.read_text()==text
    else:dest.write_text(text,encoding='utf-8')
    return s
if __name__=='__main__':
    for j in '12':
        for i in range(30):
            v=status()
            if ('saved '+j+' ') in v or 'DONE strokegrid' in v or (j=='1' and 'progress 2 ' in v):break
            time.sleep(20)
        collect(j)
