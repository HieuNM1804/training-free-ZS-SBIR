import sys,json,torch as t,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p))
from experiments.one_sketch.paths import banks
k=int(sys.argv[1]);cache=Path('/kaggle/working/rank288a')/str(k)
m=json.loads(Path('encoded.json').read_text());ref=json.loads((cache/'encoded.json').read_text());assert all(m[h]==ref[h] for h in ['qsha','model','nq']);n=m['nq']
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');w=t.jit.load(str(ck),map_location='cpu').state_dict();T,_=banks(w)
d=np.load(cache/'eval.npz');word=t.tensor(d['w'][d['q']],device='cuda').long();v=t.tensor(np.fromfile('readouts.bin','<f4').reshape(n,24,512),device='cuda');r=[];z=[]
for i in range(0,n,128):
 s=v[i:i+128]@T.T;c=word[i:i+128];g=s.gather(2,c.clamp_min(0)[:,None,None].expand(-1,24,1));rank=1+(s>g).sum(2);rank[c<0]=-1;r.append(rank.cpu().numpy());z.append(s.argmax(-1).cpu().numpy())
np.savez_compressed('depth.npz',r=np.vstack(r),w=np.vstack(z));print('depth complete')
