from fetch import *
code=(S/'compare.py').read_text();compile(code,'compare','exec');lock=D/'pair_lock.json'
def run():
 for _ in range(62):
  q=get('print(json.dumps([j.poll() for j in jobs128]))');print(q,flush=True)
  if all(k is not None for k in q):break
  time.sleep(35)
 assert q==[0,0]
 if not lock.exists():
  lock.write_text(json.dumps(dict(code=sha(code.encode()),plan=cfg['plan'],stamp=datetime.datetime.now().isoformat())))
  print(get(f'''import subprocess as sp
assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
with (rec128/'compare.py').open('x') as f:f.write({code!r})
pairs128=[]
for i in (0,1):
 wd=rec128/str(i)
 with (wd/'plog').open('xb') as f:pairs128.append(sp.Popen([sys.executable,'-Bu','../compare.py'],cwd=wd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True))
print(json.dumps([p.pid for p in pairs128]))'''),flush=True)
 assert rd(lock)['code']==sha(code.encode())
 for _ in range(90):
  w=get("print(json.dumps([[p.pid,p.poll(),(rec128/str(i)/'plog').read_text()[-280:]] for i,p in enumerate(pairs128)]))");print(w,flush=True)
  with (D/'pair_log.jsonl').open('a') as f:print(json.dumps([datetime.datetime.now().isoformat(),w]),file=f)
  if all(z[1]!=None for z in w):break
  time.sleep(32)
 assert [z[1] for z in w]==[0,0]
 for i in (0,1):
  head=f"pdir128=rec128/'{i}'\n"
  meta,n=get(head+"print(json.dumps([json.loads((pdir128/'pair.json').read_text()),(pdir128/'pair.npz').stat().st_size]))")
  dest=D/f'pair{i}.npz';buf=bytearray()
  if not dest.exists():
   for s in range(0,n,115000):buf.extend(bytes.fromhex(get(head+f"print(json.dumps((pdir128/'pair.npz').read_bytes()[{s}:{s+115000}].hex()))")))
   assert sha(buf)==meta['sha'];dest.write_bytes(buf)
  assert sha(dest.read_bytes())==meta['sha'];(D/f'pair{i}.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':run()
