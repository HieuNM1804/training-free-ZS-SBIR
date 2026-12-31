from pathlib import Path
import sys, json,hashlib,zlib,base64
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from bridge import run

def launch(tag,files,args):
    texts={f:(R/f).read_text(encoding='utf-8-sig') for f in files}
    for f,x in texts.items():compile(x,f,'exec')
    conf={'tag':tag,'files':{f:hashlib.sha256(s.encode()).hexdigest() for f,s in texts.items()},'args':args,'base':json.loads((R.parent/'without_fp31.manifest.json').read_text())}
    h=R/(tag+'.json');data=json.dumps(conf,indent=2);assert not h.exists() or h.read_text()==data;h.write_text(data)
    src='''from pathlib import Path
import json,os,subprocess as sp,hashlib,sys,zlib,base64
conf,files=json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
root=Path('/content/fp80_b32');base=root/'ab_src';d=root/'patchstudy';d.mkdir(exist_ok=True)
for f,h in conf['base'].items():assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h,f
for f,s in files.items():
 path=d/f
 if path.exists():assert path.read_text()==s,f
 else:path.write_text(s)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==conf['files'][f]
env=dict(os.environ,PYTHONPATH=str(base),FP_ROOT=str(root/'Sketchy'),FP_CLIP=str(root/'ViT-B-32.pt'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
log=d/(conf['tag']+'.log')
if not log.exists():
 with log.open('x') as w: print('started',conf['tag'],sp.Popen([sys.executable,'-Bu',*conf['args']],cwd=d,env=env,stdout=w,stderr=sp.STDOUT,start_new_session=True).pid)
print(log.read_text()[-600:])'''.replace('PAYLOAD',repr(base64.b64encode(zlib.compress(json.dumps([conf,texts]).encode())).decode()))
    print(run(src,'Sketch patch '+tag))
if __name__=='__main__': launch(sys.argv[1],sys.argv[2].split(','),sys.argv[3:])
