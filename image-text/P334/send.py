from access import *
A=Path(__file__).resolve().parent
s=(A/'metric.py').read_text();compile(s,'metric.py','exec')
print(remote(f'''s={s!r}
for d in Path('/kaggle/working/wrong308a').glob('[01]'):
 assert (d/'posterior_q.bin').exists()
 (d/'metric334d.py').write_text(s)
 with (d/'metric334d.log').open('wb') as f: print(d,sp.Popen([sys.executable,'-Bu','metric334d.py',d.name],cwd=d,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=d.name,OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
for k,n in enumerate([1000,840]):
 d=f'/kaggle/working/wrong308a/{k}/'
 for _ in range(180):
  log=remote(f"print(Path('{d}metric334d.log').read_text()[-650:])").strip()
  if log:break
  time.sleep(5)
 print(k,log,flush=True);assert str(n)==log
 get(d+'metric334d.npz',A/f'{k}.npz')


