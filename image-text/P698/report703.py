from audit import *
rows=[['ext','gallery','policy','AP','gain','lo','hi','n_classes']]
for k in range(2):
 z=np.load(A/f'p700{k}.npz');y=z['y'];ids=np.stack([np.flatnonzero(y==c) for c in np.unique(y)]);n=len(ids);assert ids.shape==(n,40)
 full=z['full'][ids].astype(float)*100;v=z['v'][ids,:,: ,0].astype(float)*100;assert v.shape==(n,40,4,33)
 ix=np.arange(n)[:,None];ii=np.arange(40);boot=np.random.default_rng(42).integers(n,size=(10000,n))
 for tag,pairs in [('full',[(full,full)]),('halves',[(v[:,:,0],v[:,:,1]),(v[:,:,1],v[:,:,0])])]:
  parts=[];glob=[]
  for a,b in pairs:
   c=a.mean(1);u=b.mean(1);g=c.mean(0).argmax();cf=c.argmax(1);q=a.argmax(2)
   parts.append(np.stack([u[:,0],u[:,g],u[np.arange(n),cf],b[ix,ii,q].mean(1)],axis=1))
   h=c[boot].mean(1).argmax(1);glob.append(u[boot,h[:,None]].mean(1)-u[boot,0].mean(1))
  mat=np.mean(parts,axis=0);assert tag!='full' or np.all(np.diff(mat.mean(0))>=-1e-9)
  for j,name in enumerate(['DD','fixed','class','query']):
   d=mat[:,j]-mat[:,0];ds=np.mean(glob,axis=0) if j==1 else d[boot].mean(1);r=[k+1,tag,name,mat[:,j].mean(),d.mean(),*np.percentile(ds,[2.5,97.5]),n];rows.append(r);print(*r[:3],np.round(r[3:7],5))
table(A/'results703.csv',rows)
