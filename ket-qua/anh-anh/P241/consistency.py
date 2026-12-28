from audit import *
from data236 import read as ref
rows=[['split','contrast','rho_AP','upper_gain','AP_stable','AP_conflict','dAP_stable','dAP_conflict','higher_in_pair','pairs']]
for k in range(2):
 m,y,x=read(A/'pair241a'/str(k));names,yo,o,h,v,ids,top=ref(k);z=x[:,:,0];s=np.load(A.parent/'P236'/str(k)/'source.npz')['src'];i,j=np.where((np.diff(np.ones((1,2)))==0));groups=np.argsort(s);a,b=np.triu_indices(32,1);u=[]
 for g in np.split(groups,np.flatnonzero(np.diff(s[groups]))+1):
  i,j=np.triu_indices(len(g),1);u.append((g[i],g[j]))
 i,j=[np.concatenate(w) for w in zip(*u)]
 for r in [1,2,3,4,7,8,10]:
  ov=(ids[:,0,:,None]==ids[:,r,None,:]).sum((1,2));match=ids[:,0,0]==ids[:,r,0];dp=z[:,4]-z[:,3];d=ov[i]-ov[j];e=z[i,4]-z[j,4];mask=(d!=0)&(e!=0);f=(d[mask]*e[mask]>0).mean();row=[k+1,r,np.corrcoef(ov,z[:,4])[0,1],np.maximum(-dp,0).mean(),z[match,4].mean(),z[~match,4].mean(),dp[match].mean(),dp[~match].mean(),f,mask.sum()];rows.append(row);print(k,r,np.round(row[2:-1],2))
 print('oracle all 4',z[:,1:5].max(1).mean())
table(A/'consistency.csv',rows)
