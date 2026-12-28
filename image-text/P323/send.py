from access import *
A=Path(__file__).resolve().parent
s=(A/'clues.py').read_text();compile(s,'clues.py','exec')
print(remote(f'''s={s!r}
for d in Path('/kaggle/working/wrong308a').glob('[01]'):
 assert (d/'posterior_q.bin').exists()
 (d/'clues323.py').write_text(s)
 with (d/'clues323.log').open('wb') as f: print(d,sp.Popen([sys.executable,'-Bu','clues323.py'],cwd=d,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=d.name,OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
for k,n in enumerate([14179,12694]):
 d=f'/kaggle/working/wrong308a/{k}/'
 for _ in range(110):
  log=remote(f"print(Path('{d}clues323.log').read_text()[-650:])").strip()
  if log:break
  time.sleep(2)
 print(k,log,flush=True);assert str(n)==log
 get(d+'clues323.npz',A/f'{k}.npz')

