from audit import *
rows=[['ext','cut','intervention','side','switch_frac','oracle_gain','class_shuffle_gain','net','lo','hi','sign_classes','p_shuffle']]
for k in [0,1]:
 z=np.load(A/f'd652{k}.npz');x=z['v'];y=z['y'];ids=np.unique(y);n=len(ids);assert n==[25,21][k] and np.array_equal(z['pairs'],[[0,0],[1,0],[3,0],[0,1],[1,1],[0,3],[3,3]])
 b=np.random.default_rng(42).integers(n,size=(10000,n));perms=np.random.default_rng(42).random((10000,n)).argsort(1)
 for c,label in [(0,'all'),(3,'200')]:
  for name,s,p in [('FP',2,5),('native',1,3)]:
   d=np.stack([x[y==j,:,c] for j in ids])*100;d=d-d[:,:,0:1];assert d.shape==(n,40,7)
   for src,l in [(s,'sketch'),(p,'photo')]:
    mask=(d[:,:,src].sum(1,keepdims=True)-d[:,:,src])>0;tar=d[:,:,p]
    # permuting class means permuting the entire mask vector as a block
    mat=tar@mask.T.astype(float)/40;gain=mat.diagonal().mean();chance=mat.mean();boot=[]
    for b0 in np.array_split(b,20):boot.extend(mat.diagonal()[b0].mean(1)-mat[b0[:,:,None],b0[:,None,:]].mean((1,2)))
    perm=mat[np.arange(n),perms].mean(1);assert abs(perm.mean()-chance)<.15
    row=[k+1,label,name,l,mask.mean(),gain,chance,gain-chance,*np.percentile(boot,[2.5,97.5]),int((mat.diagonal()>mat.mean(1)).sum()),(1+(perm>=gain).sum())/10001];rows.append(row);print(*row[:4],np.round(row[4:],4))
table(A/'results656.csv',rows)
