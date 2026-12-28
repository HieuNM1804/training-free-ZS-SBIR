from audit import *
rows=[['ext','contrast','quartile','n','estimate','lo','hi','positive_classes','classes','gross_plus','gross_minus']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');z=np.load(A.parent/f'P567/terms{k}.npz');ref=np.load(A.parent/f'P376/{k}.npz');g=a['g'];y=z['y'];x=z['x'].astype(float)*100
 assert np.array_equal(y,ref['y']) and str(a['qsha'])==str(z['qsha']) and len(y)==len(g) and np.all((g>=0)&(g<=1))
 c=np.unique(y);groups=[[ix for ix in np.array_split(np.flatnonzero(y==j)[np.argsort(g[y==j],kind='stable')],4)]for j in c]
 ranks=ref['ranks'][:,0];b=x[:,0];photo=x[:,4]-b;sketch=x[:,5]-b
 for name,v in [('gap_pp',g*100),('DD',b),('sketch',sketch),('photo',photo),('sketch_minus_photo',sketch-photo),('name_hit_pct',(ranks==1)*100.)]:
  keep=np.array([np.all(ranks[y==j]>0) for j in c]) if name=='name_hit_pct' else np.ones(len(c),bool)
  mat=np.array([[v[ix].mean()for ix in blocks]for blocks in groups])[keep]
  for j,t in enumerate(['Q1','Q2','Q3','Q4','Q4-Q1']):
   part=mat[:,j] if j<4 else mat[:,3]-mat[:,0];n=sum(len(blocks[j]) if j<4 else len(blocks[0])+len(blocks[3]) for blocks,ok in zip(groups,keep) if ok);rows.append([k+1,name,t,n,*ci(part,c[keep])])
  print(k+1,name,np.round(mat.mean(0),3),np.round(rows[-1][4:7],3),len(mat))
table(A/'effects.csv',rows)
