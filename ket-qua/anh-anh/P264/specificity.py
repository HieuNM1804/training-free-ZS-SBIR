from audit import *
rows=[['split','group','n','estimated_classes_AP50','wrong_classes_AP50_P25','wrong_beats_true','top_correct','true_best','mean_wrong','gap','lo','hi','wins','C','up','down','p_perm','ap_assigned_null','rank1_utility','mean_random_order']]
for k in (0,1):
 p=A/'specific264a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);K=len(m['names']);r=np.arange(len(y));b=x[:,1,0];z=np.concatenate([np.load(p/f)['alt']for f,_ in json.loads((p/'checksums.json').read_text())]).astype('f8')*100
 assert np.allclose(z[r,y,:,0],x[:,5:,0],atol=.0001);v=z[:,:,:,0].max(2);t=v[r,y];false=(np.arange(K)!=y[:,None]);F=np.where(false,v,-1);u=(false*v).sum(1)/(K-1); hit=((z[...,0]>=50)&(z[...,1]>=25)).any(2);rng=np.random.default_rng(42);perms=rng.random((10000,K)).argsort(axis=1)
 for tag,g in [('all',b>=0),('hard',b<20),('other',b>=20)]:
  totals=np.zeros((K,K));np.add.at(totals,y[g],v[g]);null=totals[np.arange(K),perms].sum(1)/sum(g);row=[k+1,tag,sum(g),(v[g]>=50).sum(1).mean(),(hit[g]&false[g]).sum(1).mean(),(F[g].max(1)>t[g]).mean(),(v[g].argmax(1)==y[g]).mean(),t[g].mean(),u[g].mean(),*ci(t[g]-u[g],y[g]),(1+(null>=t[g].mean()).sum())/10001,null.mean(),x[g,5,0].mean(),x[g,5:,0].mean()];rows.append(row);print(k,tag,np.round(row[2:12]+row[-4:],4))
if len(rows)>1:table(A/'specificity.csv',rows)
