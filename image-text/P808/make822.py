from pathlib import Path
s=Path('p821.py').read_text().split('for side in [0,1]')[0]+'''
def cond(u,offset):
 y=u.roll(offset,1).flip(2);m=u-u.topk(32).values[...,31:];v=y-y.topk(32).values[...,31:];d=y-u
 avg=lambda x:x.mean((0,1,2));M,V,D=map(avg,(m,v,d));m=m-M;v=v-V;d=d-D;vr=avg(m*m).clamp_min(1e-7);r=avg(m*v)/vr;l=avg(m*d)/vr;v=v-r*m;sd=avg(v*v).clamp_min(1e-7).sqrt();return M,V,D,r,l,sd,avg(d*v)/sd
for side in [0,1]:
 train=U[1-side::2];a,b=stats(train);par=[cond(train,o)for o in (0,1)]
 for j,u in enumerate(U[side::2]):
  y=u.flip(1);base=u.topk(32);to=base.indices.flip(1);m=u-base.values[...,31:];z=-m/b;bucket=t.bucketize(z,bins);obs=(y>=base.values.flip(1)[...,31:]).float();sel=m<0
  terms=[(.5*t.erfc(z/2**.5),a*(-.5*z*z).exp()/2.506628274631)]
  for M,V,D,r,l,sd,c in par:
   x=(V+r*(m-M))/sd;p=.5*t.erfc(-x/2**.5);terms.append((p,p*(D+l*(m-M))+c*(-.5*x*x).exp()/2.506628274631))
  def hits(v):return int((v.unsqueeze(-1)==to.unsqueeze(-2)).any(-1).sum())
  for h,(p,e) in enumerate(terms):
   R=t.zeros(7,5,dtype=t.float64,device='cuda');X=t.stack([t.ones_like(u),obs,p,(y-u)*obs,e],-1);R.index_add_(0,bucket[sel],X[sel].double());new=(u+sel*e).topk(32).indices
   out.append([side+2*j,h,hits(base.indices),hits(new),*R.cpu().flatten().tolist()])
np.savez_compressed('p822.npz',results=out,refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p822.py','exec');assert not Path('p822.py').exists();Path('p822.py').write_text(s)
