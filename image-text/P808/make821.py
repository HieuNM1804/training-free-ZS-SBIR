from pathlib import Path
s=Path('p820.py').read_text();a=s.index('P=load');b=s.index('def stats');s=s[:a]+'''T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True)
'''+s[b:s.index(';A=stats(U)')]+'''
bins=t.tensor([.25,.5,1.,2.,3.,4.],device='cuda');out=[]
for side in [0,1]:
 a,b=stats(U[1-side::2]);ref=U[side::2]
 for j,(u,r) in enumerate(zip(ref,ref.roll(-1,1))):
  y=u.flip(1);h=r.flip(1);m=u-u.topk(32).values[...,31:];z=-m/b;bucket=t.bucketize(z,bins);obs=(y>=y.topk(32).values[...,31:]).float();other=(h>=h.topk(32).values[...,31:]).float();p=.5*t.erfc(z/2**.5);e=a*(-.5*z*z).exp()/2.506628274631
  X=t.stack([t.ones_like(u),obs,p,(y-u)*obs,e,other,(h-u)*other,y-u,m,y-y.topk(32).values[...,31:]-m],-1);sel=m<0
  R=t.zeros(7,10,dtype=t.float64,device='cuda');R.index_add_(0,bucket[sel],X[sel].double());out.append(R.cpu().numpy())
np.savez_compressed('p821.npz',results=np.stack(out),refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
''';compile(s,'p821.py','exec');Path('p821.py').write_text(s)
