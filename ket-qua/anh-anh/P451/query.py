from audit import *
rows=[['ext','group','n','dd','linear','wins','losses','positive_contribution','negative_contribution','delta','lo','hi','oracle_on_group']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');s=z['pilot'];idx=np.searchsorted(z['S'],s);x=z['ap'][idx].astype(float)*100;d=x[:,2]-x[:,1];y=z['y'][s];r=b['ranks'][s,0];h=np.isin(s,z['deep']);assert np.array_equal(z['S'][idx],s)
 groups={'pilot':r>=0,'missing':r==0,'top1':r==1,'next31':(r>1)&(r<=32),'next480':(r>32)&(r<=512),'below512':r>512,'deep':h,'remaining':~h}
 assert sum(m.astype(int) for m in list(groups.values())[1:6]).min()==1
 for name,m in groups.items():
  if not m.any():continue
  p=np.maximum(0,d[m]).sum()/len(s);l=np.minimum(0,d[m]).sum()/len(s);row=[k+1,name,m.sum(),*x[m,1:3].mean(0),(d[m]>0).sum(),(d[m]<0).sum(),p,l,*ci(d[m],y[m])[:3],x[:,1].mean()+p];rows.append(row);print(*row[:3],np.round(row[3:],4))
table(A/'query.csv',rows)
