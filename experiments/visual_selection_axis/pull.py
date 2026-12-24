"""Take receipt-checked snapshots of the running Ext-1 evaluator, read only."""
import base64, binascii, datetime, hashlib, io, json, sys, tarfile, time, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, '.review')
from kaggle_resume import submit, collect

D = Path('ket-qua/anh-anh/P131')
ROOT = '/kaggle/working/visual131'
read = lambda f: json.loads(f.read_bytes())
sha = lambda b: hashlib.sha256(b).hexdigest()
now = lambda: datetime.datetime.now().isoformat()
START = read(D/'launch.json')
GALLERY = '1c56a8027beed19f91037273bdedb48e56ea789898de79700a146ca5b21dd91b'
assert sha((D/'visual.tgz').read_bytes()) == START['sha']
assert sha((D/'plan.md').read_bytes()) == START['plan']
with tarfile.open(D/'visual.tgz') as z:
    lock = z.extractfile('image/lock92.json').read()
    LOCK = sha(lock)
    assert json.loads(lock) == START['lock']
with np.load(D.parents[1]/'P91/results/g0/full/paired.npz') as z:
    IDS = z['sketches']
assert sha('\n'.join(IDS).encode())=='2ceb483d56e3367320ce7c4df566fa72fc73595c260dd4e963d4ef4f7b175b12'
HEADER = f"""def fetch131():
 import json, base64, io, os, pathlib, hashlib, zipfile, subprocess
 assert [p.pid for p in jobs131]=={START['jobs']} and os.getpid()=={START['kernel']}
 h=pathlib.Path({ROOT!r})
"""

def get(code):
    src = HEADER + ''.join(' '+s+'\n' for s in code.splitlines()) + 'fetch131()'
    compile(src, 'fetch131', 'exec')
    key = submit(src,'vis131get',timeout=30)
    with (D/'transfers.jsonl').open('a') as log:
        print(json.dumps(dict(at=now(),id=key,src=sha(src.encode()))), file=log)
    # A reader can observe a Windows bridge result before the writer closes it.
    for attempt in range(7):
        try:
            return json.loads(collect(key,wait=40).strip())
        except (PermissionError,json.JSONDecodeError):
            if attempt==6:raise
            time.sleep(.125*2**attempt)

def status():
    rec = get("""state=[]
for i,job in enumerate(jobs131):
 d=h/str(i)
 f=d/'image/full'
 state.append(dict(pid=job.pid,rc=job.poll(),probe=len(list((d/'image/probe').glob('*-[0-9].json'))),
       saved=sorted(int(p.stem) for p in (f/'segments').glob('*.json')),done=(f/'summary.json').exists(),
       tail=(d/'run.log').read_text()[-320:]))
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(dict(states=state,gpu=gpu)))""")
    rec['at'] = now()
    with (D/'remote.jsonl').open('a') as log:
        print(json.dumps(rec),file=log)
    return rec

def validate(dev, n, rec, blob):
    ids=IDS[dev::2]
    assert rec['status']=='partial_diagnostic' and rec['stop']==n and rec['expected']==len(ids)
    assert (n%100==0 or n==len(ids)) and 0<n<=len(ids)
    assert rec['start']==((n-1)//100)*100 and rec['sha']==sha(blob)
    assert rec['lock_sha']==LOCK and rec['gallery_sha']==GALLERY
    assert rec['query_sha']==sha('\n'.join(ids).encode())
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        assert all(len(z[k])==n-rec['start'] for k in z.files)
        np.testing.assert_array_equal(z['sketches'],ids[rec['start']:n])
        assert z['ap_all'].shape[1]==len(rec['modes'])==16
        assert z['path_data'].shape[1:]==(6,16,16)
        assert all(np.isfinite(z[k]).all() for k in z.files if k!='sketches')
        assert all(Path(s).parent.name==rec['classes'][j] for s,j in zip(z['sketches'],z['class_ids']))

def pull(dev,n):
    dest=D/'segments'/str(dev)/f'{n:05d}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    ptr=dest.with_suffix('.json')
    if ptr.exists():
        return
    cmd=f"""f=h/'{dev}/image/full/segments/{n:05d}.npz'
b=f.read_bytes()
"""
    rec,size,data=get(cmd+"""print(json.dumps([json.loads(f.with_suffix('.json').read_bytes()),len(b),b[:120001].hex()]))""")
    assert 0<size<6000000
    parts=[bytes.fromhex(data)]
    for i in range(120001,size,120001):
        parts.append(bytes.fromhex(get(cmd+f"print(json.dumps(b[{i}:{i+120001}].hex()))")))
    blob=b''.join(parts)
    assert len(blob)==size
    validate(dev,n,rec,blob)
    dest.write_bytes(blob)
    assert sha(dest.read_bytes())==rec['sha']
    with ptr.open('x') as f:json.dump(rec,f)

def evidence(dev,stage):
    dest=D/'proof'/str(dev)/stage
    if (dest/'receipt.json').exists():return
    cmd=f"""d=h/'{dev}'
f=d/'image/full'
q=io.BytesIO()
with zipfile.ZipFile(q,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in sorted([d/'run.log',*(d/'image/probe').glob('*.json'),*(d/'image/probe').glob('*.stderr'),*f.glob('*.json'),*f.glob('*.stderr')]):
  z.writestr(p.relative_to(d).as_posix(),p.read_bytes())
  z.filelist[-1].date_time=(2026,12,24,0,0,0)
b=q.getvalue()
paired=f/'paired.npz'
print(json.dumps([hashlib.sha256(b).hexdigest(),b.hex(),hashlib.sha256(paired.read_bytes()).hexdigest() if paired.exists() else None]))"""
    sig,body,full=get(cmd)
    blob=bytes.fromhex(body)
    assert sig==sha(blob)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'evidence.zip').write_bytes(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for k in z.namelist():
            assert k=='run.log' or (k.startswith(('image/probe/','image/full/')) and Path(k).suffix in ('.json','.stderr'))
            assert (dest/k).resolve().is_relative_to(dest.resolve())
            (dest/k).parent.mkdir(parents=True,exist_ok=True)
            (dest/k).write_bytes(z.read(k))
    if stage=='final':
        assert full and full==read(dest/'image/full/summary.json')['paired_sha256']
    (dest/'receipt.json').write_text(json.dumps(dict(at=now(),zip_sha=sig,paired_sha=full)))

def watch():
    failures=0
    while True:
        try:
            rec=status()
            states=rec['states']
            print(rec['at'],[(s['rc'],s['probe'],len(s['saved'])) for s in states],rec['gpu'],flush=True)
            for i,s in enumerate(states):
                if s['rc'] is not None:evidence(i,'final' if s['rc']==0 and s['done'] else 'failure')
                elif s['saved']:evidence(i,'partial')
            for n in sorted(set.union(*(set(s['saved']) for s in states))):
                for i,s in enumerate(states):
                    if n in s['saved']:pull(i,n)
            if '--watch' not in sys.argv or all(s['rc'] is not None for s in states):break
            failures=0
        except (RuntimeError,TimeoutError,PermissionError,json.JSONDecodeError,binascii.Error) as exc:
            failures+=1
            print(now(),type(exc).__name__,str(exc)[-500:],flush=True)
            if failures>=3 or '--watch' not in sys.argv:raise
        time.sleep(32)

if __name__=='__main__':watch()
