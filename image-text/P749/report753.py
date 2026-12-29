from audit import *
V=np.zeros((83,16,2,2,3));H=np.zeros((83,16,2,2));c=np.arange(83).repeat(32);r=[['endpoint','term','mean','lo','hi','positive','nc','up','down']]
for k in [0,1]:
 f=A/f'p751{k}.npz';assert sha(f)==['4125c6914556f164b5ed622d066ba15a7f4628e35f5a8ff1875244a64c53a373','2053ef6fe3ad4f657b0b7e35e0466351557971698411af935b16cf41309c6cce'][k];z=np.load(f);I=z['ids'];assert np.array_equal(I,np.arange(k,83,2));V[I]=100*z['v'][:,0].reshape(-1,16,2,2,3);H[I]=z['negH'].reshape(-1,16,2,2)
assert np.allclose(V[...,0],(15*V[...,1]+V[...,2])/16)
R=[['outcome','stratum','n','class_count','total_contribution','lo','hi','conditional','agreement','mean_gap']]
for h,key in enumerate(['all','peer','own']):
 d=V[...,1,h]-V[...,0,h];u=.5+.5*np.sign(d);mate=u[:,:,::-1];ref=(mate.sum(1,keepdims=True)-mate)/15
 z=d*(mate-ref);a=abs(d)<1;b=a[:,:,::-1];ms=[a&b,a&~b,~a&b,~a&~b];assert np.all(np.sum(ms,axis=0)==1)
 assert abs(z.mean()-float(next(row['mean']for row in csv.DictReader(open('results752.csv')) if row['endpoint']==key and row['term']=='vsControl')))<1e-9
 for n,M in zip(['both_small','target_small','mate_small','neither_small','target_ge1','mate_ge1','all'],ms+[~a,~b,a|~a]):
  q=z[M];row=[key,n,M.sum(),len(set(c[M.ravel()])),*ci((z*M).ravel(),c)[:3],q.mean(),50+50*(np.sign(d)*np.sign(d[:,:,::-1]))[M].mean(),abs(d[M]).mean()];R.append(row)
  if not h:print(n,np.round(row[2:],5))
table(A/'results753.csv',R)
