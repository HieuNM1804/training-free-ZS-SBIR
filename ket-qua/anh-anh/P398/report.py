from audit import *
rows=[['split','role','class','n','dd_deep','matched','rescued','match_hit','expected','auc','delta','ap_rescued']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');r=z['r'].astype(int);y=z['y'];w=z['w'];old=np.load(A.parent/f'P397/{k}.npz');assert np.array_equal(y,old['y']);n=len(y);i=np.arange(n)
 print(k,r.shape,y.min(),y.max(),w.shape,old['hit'].shape)
 s=old['scores'][:,k].astype(float)*100;d=r[:,0];valid=w[y]>=0
 for a,role in [(0,'DD'),(2,'direct'),(3,'relay')]:
  h=r[:,a];delta=s[:,a]-s[:,0];hit=(h[i,y]<=32)&valid;assert np.array_equal(hit,old['hit'][:,a].astype(bool))
  out=[];lab=[];g=[];auc=[];counts=[];allh=0;matched=0;pred=0
  for c in np.unique(y):
   pos=y==c;neg=~pos
   if w[c]<0:continue
   deep=pos&(d[:,c]>512);rescue=deep&hit;g.append(delta[rescue].sum()/n);counts.append(int(rescue.sum()));allh+=rescue.sum();bins=np.digitize(d[:,c],[513,1025,2049,4097,8193,16385]);exp=[];obs=[]
   for j in i[deep]:
    ctrl=neg&(bins==bins[j]);
    if ctrl.any():
     u=np.mean(h[ctrl,c]<=32);exp.append(u);obs.append(int(hit[j]));out.append(hit[j]-u);lab.append(c)
   matched+=sum(obs);pred+=sum(exp);m=h[pos,c,None]-h[neg,c];auc.append(np.mean((m<0)+.5*(m==0)))
   rows.append([k+1,role,c,pos.sum(),deep.sum(),len(obs),rescue.sum(),sum(obs),sum(exp),auc[-1],delta[pos].mean(),g[-1]])
  t=np.array(out);j=np.array(lab);loo=min(t[j!=c].mean()for c in np.unique(j));print(role,'deep',sum(d[i,y]>512),'matched',len(t),'allhit',allh,'hit',matched,'exp',round(pred,3),'CIpp',np.round(ci(t*100,j)[:3],3),'loo',loo,'auc',np.mean(auc),'counts',counts,'net contribution',sum(g),'missing',(~valid).sum(),delta[~valid].sum()/n)
table(A/'classes.csv',rows)
