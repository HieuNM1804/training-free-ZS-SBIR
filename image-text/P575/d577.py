import numpy as np,sys,json,time,torch as t
import torch.nn.functional as F
from tf_sbir import metrics
from pathlib import Path
root=Path(__file__).resolve().parent
k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((root/'expected.json').read_text())[k];idx=m.pop('idx');N=m['n'];cut=200 if k else N
old=root.parent/'wrong308a'/str(k);ref=json.loads((old/'encoded.json').read_text());assert all(m[j]==ref[j] for j in m)
g=np.load(old/'eval.npz');labs=t.from_numpy(g['p']).long();y=g['q'][idx]
for tries in range(600):
 if Path('cache.json').exists():break
 time.sleep(1)
cache=json.loads(Path('cache.json').read_text());assert cache['Q']==len(idx) and cache['N']==N
read=lambda f:np.memmap(f+'.bin',dtype='<f4',mode='c').reshape(-1,cache['width'])
Q=read('q');P=read('p')
vec=lambda x:t.from_numpy(x[:512]).cuda()
r=t.from_numpy(read('ref')[:,:512].copy()).cuda().double().view(-1,16,2,512)
txt,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)
txt=txt.double();txt-=txt.mean(0);out=[]
t.manual_seed(42)
for side in [0,1]:
 ref=r[side::2];test=r[1-side::2]
 means=test.mean((1,2));a,b=ref.unbind(2)
 signals=[means-means.mean(0),test.mean(2)-means[:,None,:],test[:,:,0]-test[:,:,1],txt]
 def axes(x):
  x=x.flatten(0,1);return t.linalg.eigh(x.T@x)[1].flip(1)
 for U in [axes(a-b),axes(a-b.roll(1,1)),t.linalg.qr(t.randn(512,512,device='cuda',dtype=t.double))[0]]:
  out.append([((x.reshape(-1,512)@U).square().reshape(-1,4,128).sum((0,2))/x.square().sum()).cpu().numpy() for x in signals])
np.savez_compressed('d577.npz',out=out)
print('done')
