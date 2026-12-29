from pathlib import Path
s=Path('pre820.txt').read_text().replace('d=u-u.new_zeros(1)','d=u');s+='''refstats=[]
for side in (0,1):
 train=U[1-side::2];test=U[side::2];st=stats(train);t0=test.topk(32).indices;target=t0.flip(2)
 for j,ma in enumerate([st,stats(train,1),st.mean(-1,keepdim=True),st[:,t.randperm(len(T))]]):
  L=test.topk(32).values[...,-1:];m=test-L;a,b=ma;u=test+(m<0)*a*(-.5*(m/b)**2).exp()/2.506628274631;pred=u.topk(32).indices
  def overlap(x,y):return (x.unsqueeze(-1)==y.unsqueeze(-2)).any(-1).sum(-1)
  refstats.extend([[side+2*i,j,*z]for i,z in enumerate(t.stack([overlap(target,t0),overlap(target,pred),32-overlap(pred,t0)],-1).sum((1,2)).tolist())])
del U,train,test
def score(q):
 u=(90*(q[1]@T.T)).log_softmax(-1);return t.stack([photo@post(q[0]),photo@post(q[1]),*[photo@complete(u,m).softmax(-1) for m in [A,B,M,S]]])
scores,checks=run(score)
np.savez_compressed('p820.npz',scores=scores,y=y,idx=idx,checks=checks,refs=refstats,refsha=cache['ref'][0],statsha=hashlib.sha256(A.cpu().numpy().tobytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p820.py','exec');Path('p820.py').write_text(s)
