import torch as t,numpy as np,json,sys,time
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);m=json.loads(Path('encoded.json').read_text());n=m['nq'];N=m['n'];assert m['beta']==90
z=np.load('eval.npz');Y=t.tensor(z['q'],device='cuda');G=t.tensor(z['p'],device='cuda');ids=z['w'][z['w']>=0]
assert n==len(Y) and N==len(G) and n==[14179,12694][k]
P=t.tensor(np.memmap('posterior_p.bin','<f4','r',shape=(N,32875)),device='cuda');Q=np.memmap('posterior_q.bin','<f4','r',shape=(n,32875))
rows=[];cut=200 if k else N;start=time.time()
for i in range(0,n,96):
 q=t.tensor(Q[i:i+96],device='cuda');y=Y[i:i+96,None];rel=G==y
 d=q@P.T;kd=((d+1)*.5).clamp(t.finfo(t.float32).eps,1.);rank=kd.topk(cut,sorted=True).indices
 hit=(G[rank]==y).float();ap=(hit.cumsum(1)/t.arange(1,cut+1,device='cuda')*hit).sum(1)/hit.sum(1).clamp_min(1)
 a=d.masked_fill(rel,-t.inf).argmax(1);q[:,ids]=0;b=(q@P.T).masked_fill(rel,-t.inf).argmax(1)
 rows.append(t.stack([a,b,hit[:,0],ap],1).cpu().numpy())
 if i%2400==0:print(i,time.time()-start)
np.savez_compressed('p462.npz',x=np.concatenate(rows),y=z['q'],g=z['p'],qsha=m['qsha'],psha=m['psha'],gallery=m['gallery']);print('done',n,time.time()-start)
