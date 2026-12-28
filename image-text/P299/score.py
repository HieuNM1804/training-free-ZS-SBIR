import torch as t,numpy as np,sys,json
from pathlib import Path
k=sys.argv[1];root=Path('/kaggle/working');d=root/'depth290a'/k;r=root/'rank288a'/k
assert json.loads((d/'encoded.json').read_text())['qsha']==json.loads((r/'encoded.json').read_text())['qsha']
e=np.load(r/'eval.npz');names=e['w'];mask=names>=0;classes=np.where(mask)[0];words=names[mask]
bank=t.load(root/'head297a'/('frozen'+k+'.pt'),weights_only=True,map_location='cpu')[0];print(bank.shape);bank=bank[words].float()
v=t.from_numpy(np.fromfile(d/'readouts.bin',dtype='<f4').reshape(len(e['q']),24,512));assert bank.shape[1]==512
s=(v@bank.T).numpy();np.savez_compressed(d/'rivals299.npz',s=s,ids=classes);print('done')