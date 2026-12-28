from pathlib import Path
import numpy as np, torch as t,sys,json
k=int(sys.argv[1]);m=json.loads(Path('encoded.json').read_text());n=m['nq'];assert n==(14179,12694)[k] and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False)
a=np.memmap('posterior_q.bin','<f4','r',shape=(n,32875));v=[];ids=[]
for j in range(0,n,256):
 x=t.tensor(a[j:j+256]);assert x.min()>0 and (x.sum(1)-1).abs().max()<2e-5
 b,h=x.topk(512);ids.append(h[:,:32].numpy());v.append(b[:,:32].numpy())
np.savez_compressed('p478.npz',h=np.vstack(ids).astype('<u2'),p=np.vstack(v),qsha=m['qsha'],model=m['model']);print('done',n)
