from strokegrid_status import remote,R
import hashlib,json,time,sys

def readlog(tag,limit=2000):
    return remote(f"from pathlib import Path as _ql\nprint(_ql('/content/fp80_b32/patchstudy/{tag}.log').read_text()[-{limit}:])",'Research logs '+tag)

def collect(tag,loops=22):
    for q in range(loops):
        s=readlog(tag,4000)
        print(s.strip().splitlines()[-1][:220],flush=True)
        if 'Traceback' in s or 'Error' in s:raise RuntimeError(s[-1000:])
        if 'DONE' in s:break
        time.sleep(14)
    for j in '12':
        name=tag+'_'+j+'.json'
        if name not in s:continue
        line=remote(f"from pathlib import Path as _ql\nprint('SELECTDATA',_ql('/content/fp80_b32/patchstudy/{name}').read_text())",'Research report '+tag+j)
        text=line.rsplit('SELECTDATA ',1)[1].splitlines()[0];assert hashlib.sha256(text.encode()).hexdigest() in s
        p=R/name;out=json.dumps(json.loads(text),indent=2);assert not p.exists() or p.read_text()==out;p.write_text(out)
        print(j,text[:2200])
if __name__=='__main__':collect(sys.argv[1])
