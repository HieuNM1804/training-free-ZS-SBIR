import torch as t,numpy as np,json,sys,base64,hashlib
from pathlib import Path
from factor558 import EXPECTED
k=int(sys.argv[1]);m=EXPECTED[k];ind=m.pop('idx');metadata=json.loads(Path('encoded.json').read_text());assert all(m[x]==metadata[x] for x in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
links=np.frombuffer(base64.b64decode(LINKS),'<u2').reshape(-1,2).astype('i8');v=t.from_numpy(links.flatten()).sort().values
v=v[t.randperm(len(v),generator=t.Generator().manual_seed(42))];j=t.arange(32875);j[v]=v.view(-1,2).flip(1).flatten();assert hashlib.sha256(j.numpy().tobytes()).hexdigest()=='7a638d93ed125162fd11db755977ff007eae4af4e0dd433b594a56eb447aa346'
link=t.from_numpy(np.stack([links,v.numpy().reshape(-1,2)])).cuda()
N=m['n'];P=t.from_numpy(np.memmap('posterior_p.bin','<f4','c',shape=(N,32875))).cuda();Q=np.memmap('posterior_q.bin','<f4','c',shape=(m['nq'],32875));g=np.load('eval.npz');labs=t.from_numpy(g['p']);y=g['q'][ind];a=np.load('p558.npz');assert np.array_equal(a['idx'],ind)
from factor558 import prepare,pair
bank=prepare(P);ids=[];rows=[];photo_ids=[];runs=[]
for i,id in enumerate(ind):
 hit=a['scores'][i,2,:2].astype(bool)
 if hit[0]==hit[1]:continue
 q=t.from_numpy(Q[id]).cuda();scores=pair(q,bank).cpu();cut=200 if k else N
 order=(((scores+1)*.5).clamp(t.finfo(t.float32).eps,1.)).topk(cut,sorted=True).indices
 hit_check=(labs[order[:,0]]==int(y[i])).numpy();assert np.array_equal(hit_check,a['scores'][i,2].astype(bool))
 ix=order[:2,0].tolist()
 if not hit[0]:ix.reverse()
 assert labs[ix[0]]==int(y[i]) and labs[ix[1]]!=int(y[i]);ids.append(i);photo_ids.append(ix);runs.append(hit_check)
 p=P[ix].double();u=p*q.double();d=u.sum(1);u=u/d[:,None];one=u.square().sum(1);mass=(p*(1-p)).sum(1);frac=2*(u[:,link[:,:,0]]*u[:,link[:,:,1]]).sum(-1)/(1-one[:,None]);assert t.isfinite(frac).all()
 rows.append(t.stack([d,one,.5*(1-one).log(),-.5*mass.log(),frac[:,0],frac[:,1]],1).cpu().numpy())
np.savez_compressed('p559b.npz',values=np.array(rows,dtype='f8'),y=y,ids=ids,photos=photo_ids,runs=runs);print('done')
