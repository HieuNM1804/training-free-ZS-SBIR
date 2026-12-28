from audit import *
# Balanced pairwise discrimination after removing arbitrary constant per-word biases.
rows=[['split','slice','reader','pairs','mean_auc','binary_acc','bias_budget','both_better','pct_above50','min_n']]
for k in range(2):
 if not (A/f'{k}.npz').is_file(): continue
 _,y,_=read(A.parent/'P288/rank288a'/str(k));z=np.load(A/f'{k}.npz');s=z['s'];ids=z['ids'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];names=[row['input'] for row in csv.DictReader(open(A.parent/'P290/results.csv')) if row['split']==str(k+1)];assert names[-1]=='any'
 for tag,q in [('covered',r>0),('outside32',r>32),('outside512',r>512)]:
  pairs=[];counts=[]
  for i,a in enumerate(ids):
   for j,b in enumerate(ids[:i]):
    u=s[q&(y==a),:,i]-s[q&(y==a),:,j];v=s[q&(y==b),:,i]-s[q&(y==b),:,j]
    if min(len(u),len(v))<2: continue
    counts.append(min(len(u),len(v)))
    def auc(x,z):
     zz=np.sort(z);return ((np.searchsorted(zz,x,'left')+np.searchsorted(zz,x,'right'))*.5).mean()/len(z)
    ac=np.array([auc(x,z) for x,z in zip(u.T,v.T)]);ab=((u>0).mean(0)+(v<0).mean(0))*.5
    pairs.append([ac,ab,ac-ab,(u.mean(0)>0)&(v.mean(0)<0),ac>.5])
  mean=np.mean(pairs,0)*100
  for j,n in enumerate(names[:-1]):rows.append([k+1,tag,n,len(counts),*mean[:,j],min(counts)])
  print(k,tag,len(counts),names[0],mean[:,0].round(2),'max',names[mean[0].argmax()],mean[0].max().round(2))
table(A/'pairs.csv',rows)
