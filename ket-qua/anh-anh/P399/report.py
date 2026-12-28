from audit import *
rows=[['split','set','eligible','matched','recovered','match_recovered','expected','metric','value','lo','hi','wins','classes','pos','neg']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');r=z['r'].astype(int);y=z['y'];dd=np.load(A.parent/f'P376/{k}.npz');n=len(y);i=np.arange(n);assert np.array_equal(y,dd['y']) and z['gridsha']==dd['gridsha'] and n==[14179,12694][k]
 m,_,_=read(A.parent/f'P350/residual350a/{k}');pilot=np.isin(i,m['indices']);d=r[:,0];h=r[:,2];s=d[i,y];pos=s>512;print('DD check',k,n,np.count_nonzero(s-dd['ranks'][:,0]),np.max(abs(s-dd['ranks'][:,0])))
 assert np.array_equal(s,dd['ranks'][:,0]);assert np.array_equal(h[m['indices']]<=32,np.load(A.parent/f'P398/{k}.npz')['r'][:,3]<=32)
 for name,use in [('nonpilot',~pilot),('all',i>=0)]:
  ix=i[pos&use];obs=[];exp=[];auc=[];lab=[];pairs=[]
  for j in ix:
   c=y[j];q=i[(y!=c)&use&(d[:,c]>512)];dist=np.maximum(s[j]/d[q,c],d[q,c]/s[j]);u=q[dist<=min(1.05,np.partition(dist,9)[9])]
   if len(u)==0:continue
   obs.append(int(h[j,c]<=32));exp.append(np.mean(h[u,c]<=32));auc.append(np.mean((h[u,c]>h[j,c])+.5*(h[u,c]==h[j,c])));lab.append(c);pairs.append(len(u))
  head=[k+1,name,len(ix),len(lab),sum(h[ix,y[ix]]<=32),sum(obs),sum(exp)]
  print(head,'controls',np.percentile(pairs,[0,50,100]))
  for metric,v in [('excess_pp',100*(np.array(obs)-exp)),('win_pct',100*np.array(auc))]:
   c=ci(v,np.array(lab));rows.append(head+[metric,*c]);print(metric,np.round(c[:3],4))
table(A/'specificity.csv',rows)
