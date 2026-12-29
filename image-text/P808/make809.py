from pathlib import Path
from textwrap import dedent
s=Path('../P630/d630.py').read_text().split('photo=post')[0];r=Path('p808c.py').read_text();s+='from experiments.one_sketch.paths import IDBITS,IDSHA\nfrom experiments.one_sketch.visual import Transformer,LayerNorm\nfrom torch.nn.functional import normalize\nimport base64\nids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype("<i4");assert hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA and len(ids)==len(T)\n';a=r.index(' ck,=');b=r.index(' B={key');s+=dedent(r[a:b]).replace('CHECKPOINT_SHA',"cache['sha']").replace('n=tokens.shape[-1]','n=8');s+='''def text(v):return t.cat([embed(t.tensor([[49406,320,1125,539,518,int(i),269,49407]for i in chunk],device='cuda'))for chunk in np.array_split(v,257)])
V=text(ids);del enc,w,tok,pos,proj,ln
A=P[:N,0];H=post(A);details=[]
def score(q):
 u=post(q[1]);j=u.argmax();a=u[j];p=H[:,j].double();v=u.clone();v[j]=0;z=H@v;den=1-p;near=den<1e-3
 if near.any():
  r=H[near].clone();r[:,j]=0;den[near]=r.double().sum(1)
 b=z.double()/den;D=(90*(A@(V[j]-T[j]))).double();g=t.sigmoid(p.log()-den.log()+D);e=H@u;re=b*(1-p)+p*a;err=(e-re).abs().max();assert err<1e-5,err
 X=t.stack([p,g]);Y,o=t.sort(X,stable=True);rank=o.argsort();level=Y[1][rank[0]];order=Y[0][rank[1]];m=t.stack([g,level,order]);s=b+m*(a-b);details.append([int(j),float(a),float(err),*map(int,(Y[:,1:]==Y[:,:-1]).sum(1))]);return t.cat([t.stack([H@post(q[0]),e]),s.float(),X.float()])
scores,checks=run(score)
np.savez_compressed('p809.npz',scores=scores,y=y,idx=idx,checks=checks,details=details,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p809.py','exec');Path('p809.py').write_text(s)
