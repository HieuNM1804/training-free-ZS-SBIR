from pathlib import Path
import json,hashlib,time,datetime,sys
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
S=Path(__file__).parent;d=Path('ket-qua/anh-anh/P138');rd=lambda f:json.loads(f.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
code=(S/'pairs.py').read_bytes();compile(code,'pairs','exec')
lock=dict(input=[{k:rd(d.parent/f'P128/done{i}.json')[k] for k in ('sha','rank','score')} for i in (0,1)],plan=sha((d/'plan.md').read_bytes()),script=sha(code))
def call(src):
 k=submit('import json,os,sys,subprocess,pathlib\nr138=pathlib.Path("/kaggle/working/visual138b")\n'+src,'vis138',40)
 with (d/'bridge.jsonl').open('a') as f: print(json.dumps([datetime.datetime.now().isoformat(),k,sha(src.encode())]),file=f)
 return json.loads(collect(k,50))
if __name__=='__main__':
 if '--start' in sys.argv:
  with (d/'lock-b.json').open('x') as f:json.dump(lock,f,indent=2)
  print(call(f'''r138.mkdir()
(r138/'pairs.py').write_bytes({code!r})
(r138/'lock.json').write_text({json.dumps(lock)!r})
with (r138/'run.log').open('xb') as f:
 job138=subprocess.Popen([sys.executable,'-Bu','pairs.py'],cwd=r138,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(job138.pid))'''),flush=True)
 assert rd(d/'lock-b.json')==lock
 for _ in range(100):
  rc,log=call("print(json.dumps([job138.poll(),(r138/'run.log').read_text()[-520:]]))");print(rc,log,flush=True)
  if rc!=None:break
  time.sleep(15)
 assert rc==0
 res,n=call("print(json.dumps([json.loads((r138/'result.json').read_text()),(r138/'agg.npz').stat().st_size]))")
 data=b''.join(bytes.fromhex(call(f"print(json.dumps((r138/'agg.npz').read_bytes()[{k}:{k+80000}].hex()))")) for k in range(0,n,80000))
 assert sha(data)==res['sha'];(d/'agg.npz').write_bytes(data);(d/'result.json').write_text(json.dumps(res,indent=2));print(res)

