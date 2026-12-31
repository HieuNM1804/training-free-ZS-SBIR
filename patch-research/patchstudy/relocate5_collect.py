from strokegrid_status import R,remote
import json,time,sys,hashlib,zlib,base64
src=(R/'relocate5_stats.py').read_text(encoding='utf-8-sig')
loader='''
import zlib,base64
r=Path('/content/fp80_b32/patchstudy');zs=[];hs=[]
for v in versions:
 path=r/f'relocate5_{v}_{split}.npz';sha=hashlib.sha256(path.read_bytes()).hexdigest();hs.append(sha)
 assert sha in (r/f'relocate5{v}.log').read_text()
 zs.append(dict(np.load(path)))
cat=lambda name:np.concatenate([z[name] for z in zs])
ids=cat('ids');order=np.argsort(ids);assert len(set(ids))==len(ids)
if len(zs)==2:assert np.array_equal(ids[order],np.arange([14179,12694][int(split)-1]))
rel=metrics5(cat('ap')[order].astype(float),cat('x')[order].astype(float),cat('y')[order])
rel.update(split=split,kd=float(cat('kd').max()),hashes=hs)
rel64=base64.b64encode(zlib.compress(json.dumps(rel,allow_nan=False).encode())).decode();print('R5DATA',hashlib.sha256(rel64.encode()).hexdigest(),rel64)
'''
def collect(mode,j):
    vs=['pilot','rest'] if mode=='full' else [mode]
    result=remote(src+f'\nversions={vs!r};split={j!r}\n'+loader,'Relocation metrics '+mode+j)
    sha,b=result.rsplit('R5DATA ',1)[1].split()[:2];assert hashlib.sha256(b.encode()).hexdigest()==sha
    value=json.loads(zlib.decompress(base64.b64decode(b)));print(j,value,flush=True)
    assert value['kd']<.01 and value['primary']['queries']<=value['n']
    if mode=='full':assert abs(value['best5']-[78.119,78.769][int(j)-1])<.01
    path=R/f'relocate5_{mode}{j}.json';text=json.dumps(value,indent=2);assert not path.exists() or path.read_text()==text
    path.write_text(text,encoding='utf8');return value

def status(mode):
    return remote(f"from pathlib import Path as _p5\nprint(_p5('/content/fp80_b32/patchstudy/relocate5{mode}.log').read_text()[-1600:])",'Relocation '+mode+' progress')
if __name__=='__main__':
    mode=sys.argv[1];which='rest' if mode=='full' else mode
    for i in range(15):
        v=status(which);print(v[-450:],flush=True)
        if 'Traceback' in v:raise RuntimeError(v)
        if 'DONE '+which in v:break
        time.sleep(12)
    if 'DONE '+which in v:
        for j in '12':collect(mode,j)
