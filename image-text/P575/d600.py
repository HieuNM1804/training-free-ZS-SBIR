from pathlib import Path
import torch as t,sys,numpy as np,json
k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
p=Path.cwd().parent;w=53*512+49
refs=np.memmap('ref.bin',dtype='<f4',mode='c',shape=(83,16,2,w))
g=np.empty((83,16,2048),np.float32)
for h in [0,1]:
 d=p/str(h);n=len(range(h,83,2));assert json.loads((d/'photos585.json').read_text())['N']==16*n
 g[h::2]=np.memmap(d/'refs585.bin',dtype='<f4',mode='c',shape=(n,16,w))[:,:,:2048]
T=t.load(p/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
G=t.from_numpy(g.reshape(-1,4,512)).cuda()
D=(90*(G[:,0]@T.T)).softmax(-1)
def score(z):return t.stack([G[:,3]@z[3],D@(90*(z[0]@T.T)).softmax(0)])
vals=[];hist=[]
for i in range(k,83,2):
 for r in refs[i].reshape(32,w):
  scores=score(t.from_numpy(r[:2048].copy()).cuda().reshape(4,512));assert scores.isfinite().all()
  order=((scores+1)*.5).cpu().topk(1328).indices
  hit=(order//16==i).float();assert (hit.sum(1)==16).all()
  wrong=(order//16)[~hit.bool()].view(2,-1)[:,:50]
  hist.append(t.stack([t.bincount(x,minlength=83) for x in wrong]).byte().numpy())
  vals.append(((hit.cumsum(1)*hit)/t.arange(1,1329)).sum(1).numpy()/16)
np.savez_compressed('d600.npz',h=np.array(hist).reshape(-1,16,2,2,83),ap=np.array(vals).reshape(-1,16,2,2),ids=np.arange(k,83,2));print('done')
