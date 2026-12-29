import numpy as np,csv,hashlib
from pathlib import Path
z=np.load('p8571.npz');assert z['code']==hashlib.sha256(Path('p857.py').read_bytes()).hexdigest();names=z['classes'].tolist();g=z['grp'];y=z['y'];word=z['words'][2];idx=[0,19];p=z['prob'][:,idx,2].astype(float);q=z['top'][:,idx]==word;logit=np.log(p)-np.log1p(-p);w=y==names.index('window');door=y==names.index('door');assert w.sum()==554 and door.sum()==578
R=[['other','n','before','after','delta_pp','lo','hi','window_top0','window_top1','other_top0','other_top1','logodds_window','logodds_other']]
for key,m in [('door',door),('remaining',~(w|door)),('all_nonwindow',~w)]:
 rng=np.random.default_rng(42);iw=np.where(w)[0];ik=np.where(m)[0];ug,j=np.unique(g[iw],return_inverse=True);vg,k=np.unique(g[ik],return_inverse=True);S=np.stack([np.bincount((j[:,None]*len(vg)+k).ravel(),weights=(.5+.5*np.sign(p[iw,h,None]-p[ik,h])).ravel(),minlength=len(ug)*len(vg)).reshape(len(ug),-1) for h in range(2)]);a=S.sum((1,2))/len(j)/len(k);x=S[1]-S[0];N=np.bincount(j);M=np.bincount(k);cl=[np.where(np.isin(vg,np.unique(g[m&(y==c)])))[0] for c in np.unique(y[m])];assert sum(map(len,cl))==len(vg);vals=[]
 for _ in range(20):
  L=rng.multinomial(len(ug),np.ones(len(ug))/len(ug),500);B=np.zeros((500,len(vg)))
  for cc in cl:B[:,cc]=rng.multinomial(len(cc),np.ones(len(cc))/len(cc),500)
  vals.extend(100*((L@x)*B).sum(1)/((L@N)*(B@M)))
 row=[key,len(k),*a,100*(a[1]-a[0]),*np.percentile(vals,[2.5,97.5]),*q[w].sum(0),*q[m].sum(0),np.diff(logit[w]).mean(),np.diff(logit[m]).mean()];print(key,np.round(row[1:],6));R.append(row)
with open('auc859.csv','w',newline='')as f:csv.writer(f).writerows(R)
