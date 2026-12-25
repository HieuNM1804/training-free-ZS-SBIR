from pathlib import Path
import io,json,hashlib,tarfile,sys,base64,gzip,re,ast
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
root=Path(__file__).resolve().parent
out=Path('ket-qua/side-fp49-b1-z')
p=Path('.method-worktrees/paired-detailed-language')
sha=lambda b:hashlib.sha256(b).hexdigest()
with tarfile.open('ket-qua/anh-anh/P166/visual.tgz') as z:
 f={k[6:]:z.extractfile(k).read() for k in z.getnames() if k.startswith('image/')}
 runner=z.extractfile('run92.py').read().decode().split('probe_rc=')[0]+"sp.check_call([sys.executable,'-Bu','-m','experiments.one_sketch.evaluate','full','--full'])\n"
base='experiments/one_sketch/'
read=lambda k:(p/k).read_text(encoding='utf8')
def put(k,s):
 if isinstance(s,str):s=s.encode()
 if k.endswith('.py'):ast.parse(s)
 f[k]=s
paths=f[base+'paths.py'].decode().split('    def linear(y):')[0]+'''    return t.stack([read(native[0]),ar(fp),message(fp)],1)
'''
put(base+'paths.py',paths)
put(base+'model.py',read('baselines/text601_k8_sum/native_clip.py'))
put(base+'native_ids.npy',(p/'experiments/ext1_pair_replay/native_ids.npy').read_bytes())
words=[k['short'] for k in json.loads(read(base+'word_banks.json'))]
put(base+'public.json',json.dumps(words,separators=(',',':')))
text=read('experiments/ext1_pair_replay/role_zsingle.py').split('@t.inference_mode()')[0]
text+='\nimport torch, torch.nn.functional as F\nfrom types import SimpleNamespace\n'+read(base+'b1.py')
text+='\ndef rebuild('+read('tf_sbir/explicit_prompt_geometry.py').split('def rebuild(')[1].split('def operators')[0]
text+='\ndef encode('+read(base+'menu.py').split('def encode(')[1]
put(base+'text.py',text)
M=['CLIP','FP_route','FP_vector','B1','B1_route','B1_vector','Z','Z_route','Z_vector']
w=f[base+'worker.py'].decode().replace('from .visual import VisionTransformer','from .model import build_model\nfrom .text import prompts, encode as bank, query, rebuild').replace('from .paths import encode,compare','from .paths import encode')
w=re.sub('^MODES=.*$', 'MODES='+repr(M),w,flags=re.M)
w=w.replace('self.visual=model','self.visual=model.visual').replace('self.features=t.cat(chunks).contiguous()', '''self.features=t.cat(chunks).transpose(0,1).contiguous()
        rows=json.loads(Path(__file__).with_name('public.json').read_bytes())
        pub=t.zeros((2,601,77),dtype=t.long)
        for r,rr in enumerate(rows):
            for j,row in enumerate(rr):pub[r,j,:len(row)]=t.tensor(row)
        self.geom=rebuild(*(bank(model,x)[0] for x in pub))
        (self.qtext,eq),(ptext,ep)=[bank(model,x) for x in prompts()]
        self.err=[eq,ep]
        self.gallery=t.empty(3,count,len(ptext),device='cuda')
        for i,x in enumerate(self.features.unbind()):
            for j,part in enumerate(x.split(256)):
                self.gallery[i,j*256:j*256+len(part)]=(100*(part@ptext.T)).softmax(-1)
        print('banks ready',self.err,file=sys.stderr,flush=True)''')
w=w.replace('return compare(self.features,f)', '''a=[x@q for x,q in zip(self.features,f)]
        b=[x@query(self.geom,q[None],601,30.)[0] for x,q in zip(self.features,f)]
        z=[x@(100*(self.qtext@q)).softmax(0) for x,q in zip(self.gallery,f)]
        return t.stack(a+b+z)''')
w=w[:w.index('    weights=')]+'''    model=build_model(t.jit.load(str(ck),map_location='cpu').state_dict())
'''+w[w.index('    model=model.float'):]
w=w.replace('encoder="visual_only"','encoder="CLIP",eot_error=index.err')
put(base+'worker.py',w)
e=f[base+'evaluate.py'].decode()
e=e[e.index('import argparse'):]
e=re.sub('^from .diagnostics import .*$', 'MODES='+repr(tuple(M))+"\nFIELDS=['AP','P100','AP200','P200']\nANCHORS=[0,0,0,3,3,3,6,6,6]",e,flags=re.M)
e=e[:e.index('def measure(')]+'''def evaluate(scores,label,gallery):
    batch=[(x,label) for x in scores]
    return torch.cat([metrics.evaluate_batch(batch,gallery,0,100),metrics.evaluate_batch(batch,gallery,200,200)],1).numpy()

'''+e[e.index('def audit('):]
e=e[:e.index('            from .path_pairs')]+e[e.index('            for i, path in enumerate(paths):'):]
e=e[:e.index('                values[i],')]+'''                values[i]=evaluate(scores,label,gallery)
'''+e[e.index('                if i==0:'):]
e=re.sub('^ +persist_partial.*$', '', e,flags=re.M)
e=e[:e.index('    n, excluded')]+'''    z=dict(sketches=ids,class_ids=labels,classes=names,modes=modes,**dict(zip(FIELDS,values.transpose(2,0,1))))
'''+e[e.index('    np.savez_compressed(archive'):]
put(base+'evaluate.py',e)
extra=[base+k for k in ('model.py','native_ids.npy','public.json','text.py')]
put('audit/launch.py',f['audit/launch.py'].decode().replace('FILES = [','FILES = '+repr(extra)+'+['))
lock={k:sha(v.replace(b'\r\n',b'\n') if k.endswith('.py') else v) for k,v in f.items() if k!='lock92.json'}
put('lock92.json',json.dumps(lock))
put('run.py',runner)
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w') as z:
 for k,v in sorted(f.items()):
  info=tarfile.TarInfo(k);info.size=len(v);z.addfile(info,io.BytesIO(v))
b=gzip.compress(buf.getvalue(),mtime=0)
print(sha(b),len(b))
target=out/'runtime.tgz'
if target.exists():assert target.read_bytes()==b
else:target.write_bytes(b)
if '--start' in sys.argv:
 code=f'''def launch_side49(b):
 import os,subprocess as sp,tarfile,io,json,sys,hashlib
 from pathlib import Path
 assert all(p.poll()==0 for p in jobs166)
 assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 assert hashlib.sha256(b).hexdigest()=={sha(b)!r}
 root=Path('/kaggle/working/side49bz');root.mkdir();jobs=[]
 for i in range(2):
  d=root/str(i)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as s:
   jobs.append(sp.Popen([sys.executable,'-Bu','run.py'],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=s,stderr=sp.STDOUT,start_new_session=True))
 print(json.dumps(dict(sha=hashlib.sha256(b).hexdigest(),jobs=[p.pid for p in jobs])))
 return jobs
side49jobs=launch_side49(__import__('base64').b64decode({base64.b64encode(b)!r}))'''
 key=submit(code,'side49bz');print(key,flush=True)
 s=collect(key);print(s);(out/'launch.json').write_text(s)
