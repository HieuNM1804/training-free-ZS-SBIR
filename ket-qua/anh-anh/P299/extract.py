from access import *
A=Path(__file__).resolve().parent
code="""import torch as t,numpy as np,sys,json
from pathlib import Path
k=sys.argv[1];root=Path('/kaggle/working');d=root/'depth290a'/k;r=root/'rank288a'/k
assert json.loads((d/'encoded.json').read_text())['qsha']==json.loads((r/'encoded.json').read_text())['qsha']
e=np.load(r/'eval.npz');names=e['w'];mask=names>=0;classes=np.where(mask)[0];words=names[mask]
bank=t.load(root/'head297a'/('frozen'+k+'.pt'),weights_only=True,map_location='cpu')[0];print(bank.shape);bank=bank[words].float()
v=t.from_numpy(np.fromfile(d/'readouts.bin',dtype='<f4').reshape(len(e['q']),24,512));assert bank.shape[1]==512
s=(v@bank.T).numpy();np.savez_compressed(d/'rivals299.npz',s=s,ids=classes);print('done')"""
(A/'score.py').write_text(code)
for k in ('0','1'):
 f=A/f'{k}.npz'
 if f.exists():continue
 print(remote(f"z=sp.run([sys.executable,'-c',{code!r},'{k}'],env=dict(os.environ,OMP_NUM_THREADS='2'),capture_output=True,text=True);print(z.stdout,z.stderr)"));get('/kaggle/working/depth290a/'+k+'/rivals299.npz',f)
