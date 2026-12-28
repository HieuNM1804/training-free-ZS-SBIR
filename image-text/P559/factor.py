import torch as t,numpy as np,json,sys,base64,hashlib
from pathlib import Path
from factor558 import EXPECTED
k=int(sys.argv[1]);m=EXPECTED[k];ind=m.pop('idx');metadata=json.loads(Path('encoded.json').read_text());assert all(m[x]==metadata[x] for x in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
links=np.frombuffer(base64.b64decode(LINKS),'<u2').reshape(-1,2).astype('i8');v=t.from_numpy(links.flatten()).sort().values
v=v[t.randperm(len(v),generator=t.Generator().manual_seed(42))];j=t.arange(32875);j[v]=v.view(-1,2).flip(1).flatten();assert hashlib.sha256(j.numpy().tobytes()).hexdigest()=='7a638d93ed125162fd11db755977ff007eae4af4e0dd433b594a56eb447aa346'
link=t.from_numpy(np.stack([links,v.numpy().reshape(-1,2)])).cuda()
N=m['n'];P=t.from_numpy(np.memmap('posterior_p.bin','<f4','c',shape=(N,32875))).cuda();Q=np.memmap('posterior_q.bin','<f4','c',shape=(m['nq'],32875));g=np.load('eval.npz');labs=t.from_numpy(g['p']);y=g['q'][ind];a=np.load('p558.npz');assert np.array_equal(a['idx'],ind)
rows=[]
for i,id in enumerate(ind):
 q=t.from_numpy(Q[id]).cuda();sim=((q@P.T).cpu()+1)*.5;order=sim.topk(200 if k else N).indices;rel=labs[order]==int(y[i]);assert int(rel[0])==int(a['scores'][i,2,0]);ix=[int(order[0]),int(sim.masked_fill(labs==int(y[i]) if rel[0] else labs!=int(y[i]),-1).argmax())]
 if not rel[0]:ix.reverse()
 p=P[ix].double();u=p*q.double();d=u.sum(1);u=u/d[:,None];one=u.square().sum(1);mass=(p*(1-p)).sum(1);frac=2*(u[:,link[:,:,0]]*u[:,link[:,:,1]]).sum(-1)/(1-one[:,None]);assert t.isfinite(frac).all()
 rows.append(t.stack([d,one,.5*(1-one).log(),-.5*mass.log(),frac[:,0],frac[:,1]],1).cpu().numpy())
np.savez_compressed('p559.npz',values=np.array(rows,dtype='f4'),y=y);print('done')
