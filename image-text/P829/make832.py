from pathlib import Path
s=Path('../P808/p823.py').read_text();s=s[:s.index('def stats')]+Path('model.txt').read_text()+'''
r=load('ref')[:,1].reshape(83,16,2,512);U=(90*(r@T.T)).log_softmax(-1);B=T-T.mean(0);W=B[t.randperm(len(T))]
C=context(U,B);H=context(U,W)
def make(train):
 u=U[train];a=C[train];return [moments(u,a,0),moments(u,t.zeros_like(a),0),moments(u,a,1),moments(u,H[train],0)]
ref=[]
for side in [0,1]:
 params=make(slice(1-side,None,2))
 for j in range(side,83,2):
  u=U[j];ix=u.topk(32).indices;goal=ix.flip(1);g=t.zeros_like(u,dtype=t.bool).scatter_(-1,goal,True);sel=margin(u)<0
  hits=lambda i:int(g.gather(-1,i).sum())
  for h,(c,a) in enumerate(zip([C[j],t.zeros_like(C[j]),C[j],H[j]],params)):
   new,p=impute(u,c,a);best=p.masked_fill(~sel,-1).topk(32).indices
   ref.append([j,h,hits(ix),hits(new.topk(32).indices),hits(best),int((sel&g).sum()),float((p[sel]-g[sel].float()).square().sum())])
params=make(slice(None));del r,U,C,H,R,G
aux=[]
def score(q):
 u=(90*(q[1]@T.T)).log_softmax(-1);c=context(u,B);v=[impute(u,x,a)[0]for x,a in zip([c,t.zeros_like(c),c,context(u,W)],params)]
 aux.append([int((~t.isin(z.topk(32).indices,u.topk(32).indices)).sum())for z in v]);return t.stack([photo@post(q[0]),photo@post(q[1]),*[photo@z for z in v]])
scores,checks=run(score)
np.savez_compressed('p832.npz',scores=scores,checks=checks,y=y,idx=idx,ref=ref,aux=aux,statsha=hashlib.sha256(t.stack(params[0]).cpu().numpy().tobytes()).hexdigest(),refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p832.py','exec');Path('p832.py').write_text(s)
