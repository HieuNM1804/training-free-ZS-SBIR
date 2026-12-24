from pathlib import Path
import json,datetime,sys,hashlib,ast,tarfile,io,gzip
W=Path(__file__).resolve().parent; D=Path('ket-qua/anh-anh/P117'); A=W/'image';B=A/'experiments/one_sketch'
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def freeze():
 sys.path.insert(0,str(A/'audit'));from launch import manifest,SHA
 parent=D.parent/'P115/visual.tgz';assert sha(parent.read_bytes())==read(parent.parent/'launch.json')['sha']
 with tarfile.open(parent) as z:
  for k in ['experiments/one_sketch/visual.py','tf_sbir/data.py','tf_sbir/metrics.py','audit/guard.py']:
   assert (A/k).read_bytes()==z.extractfile('image/'+k).read()
  for k,end in [('paths.py','    pairs='),('worker.py','MODES=')]:
   s=z.extractfile('image/experiments/one_sketch/'+k).read().decode();x=(B/k).read_text();assert x.split(end)[0]==s.split(end)[0]
   if k=='worker.py':assert x.split(end)[1].splitlines()[1:]==s.split(end)[1].splitlines()[1:]
 cfg=read(D/'inventory.json'); assert cfg['ck']==SHA
 modes=['CLIP','FP','Qproj','P01','Psham']
 for k in ('diagnostics.py','worker.py'):
  assert list(next(ast.literal_eval(x.value) for x in ast.parse((B/k).read_bytes()).body if isinstance(x,ast.Assign) and x.targets[0].id=='MODES'))==modes
 lock=manifest(A);files={'image/'+k:(A/k).read_bytes() for k in lock};files['image/lock92.json']=json.dumps(lock,indent=2).encode()
 for k in ['inventory.py','freeze.py','start.py','verify.py']:files[k]=(W/k).read_bytes()
 for k,v in files.items():
  if k.endswith('.py'):compile(v,k,'exec')
 data=dict(when=datetime.datetime.now().astimezone().isoformat(),seed=42,draws=10000,inventory=cfg,source=sha(parent.read_bytes()),files={k:sha(v) for k,v in files.items()},modes=modes,candidate='P01',controls=modes[:3]+modes[4:],read='FP 49 both except photo block 11 x+MLP(LN(x+a)), CLIP ViT-B/32 fp32 visual frozen, cosine',rgb='PIL RGB 224 square bilinear CLIP mean std, sketch 1 photo 64, preserve duplicates',protocol='offline T4 driver 580.178.04 CUDA 13, CPU KD TorchMetrics, Ext2 AP200 P200 TU APall P100, native topk, paired class percentile CI95, corrected/broken all, entered/exited 200',decision='Requested exploratory transfer only, no selection. M>=75 and +1.5 vs Qproj, report vs FP and sham and CLIP per split, paired bounds >0 to claim improvement. Ext1 mechanism already failed. No TU tuning or preview.')
 raw=json.dumps(data,indent=2).encode();files['lock.json']=raw
 stream=io.BytesIO()
 with tarfile.open(fileobj=stream,mode='w') as t:
  for k,v in sorted(files.items()):
   inf=tarfile.TarInfo(k); inf.size=len(v); t.addfile(inf,io.BytesIO(v))
 blob=gzip.compress(stream.getvalue(),mtime=0)
 for k,v in [('lock.json',raw),('sealed.tgz',blob)]:
  with (D/k).open('xb') as f:f.write(v)
 print('lock',sha(raw),'bundle',sha(blob))
if __name__=='__main__':freeze()
