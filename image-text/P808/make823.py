from pathlib import Path
s=Path('p820.py').read_text().split('refstats=[]')[0];b=Path('p822.py').read_text();s+=b[b.index('def cond('):b.index('for side in [0,1]')];s+='''
C=cond(U,0);E=cond(U,1);ix=t.randperm(len(T));F=tuple(x[ix]for x in C);del U
def pred(u,params):
 M,V,D,r,l,sd,c=params;m=u-u.topk(32).values[-1];x=(V+r*(m-M))/sd;p=.5*t.erfc(-x/2**.5);e=p*(D+l*(m-M))+c*(-.5*x*x).exp()/2.506628274631
 return (u+(m<0)*e).softmax(-1)
def score(q):
 u=(90*(q[1]@T.T)).log_softmax(-1);return t.stack([photo@post(q[0]),photo@post(q[1]),photo@pred(u,C),photo@pred(u,E),photo@complete(u,A).softmax(-1),photo@pred(u,F)])
scores,checks=run(score)
np.savez_compressed('p823.npz',scores=scores,y=y,idx=idx,checks=checks,refsha=cache['ref'][0],statsha=hashlib.sha256(t.stack(C).cpu().numpy().tobytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p823.py','exec');Path('p823.py').write_text(s)
