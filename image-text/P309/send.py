from access import *
import io,zlib
A=Path(__file__).resolve().parent
for k in [0,1]:
 t=np.load(A.parent/'P301'/f'{k}.npz');h=t['h'];z=np.load(A.parent/'P302'/f'{k}.npz');v=z['ap'].argmax(-1)[:,h];y=t['y'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];b=io.BytesIO();np.savez_compressed(b,h=h.astype('u2'),v=v.astype('u1'),y=y,r=r);bb=b.getvalue();rd=f'/kaggle/working/wrong308a/{k}'
 for j in range(0,len(bb),72000):
  print(k,j,len(bb),flush=True);remote(f"with open('{rd}/in309.npz','{'wb'if not j else 'ab'}') as f:f.write(base64.b64decode('{base64.b64encode(bb[j:j+72000]).decode()}'))")
 code=(A/'geometry.py').read_text();compile(code,'geometry.py','exec')
 print(remote(f'''d=Path('{rd}');assert hashlib.sha256((d/'in309.npz').read_bytes()).hexdigest()=='{sha(bb)}'
(d/'geometry.py').write_text({code!r});print(sp.check_output([sys.executable,'-Bu','geometry.py'],cwd=d,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')).decode())'''))
 get(rd+'/geom309.npz',A/f'{k}.npz')
