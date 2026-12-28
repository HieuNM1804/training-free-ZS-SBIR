from audit import *
from data236 import read as ref
rows=[['split','stratum','contrast','queries','diff','lo','hi','won','C','up','down','sketch_up','sketch_down','min_drop1','max_drop1']]
for k in range(2):
 p=A/'med249a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);assert m['indices']==list(range(len(y)));z=x[:,:,0];_,b,_,h,v,ids,t=ref(k);a=np.load(A.parent/'P236'/str(k)/'dominance.npz')['a'];assert np.array_equal(b,y) and np.array_equal(t[:,6],a[:,1]);good=a[:,3]==1;same=a[:,15]==a[:,16]
 for name,d in [('DD',z[:,4]-z[:,1]),('medium',z[:,5]-z[:,1]),('article',z[:,6]-z[:,1]),('medium_a',z[:,4]-z[:,6]),('article_D',z[:,4]-z[:,5]),('interaction',z[:,4]-z[:,5]-z[:,6]+z[:,1]),('via',z[:,2]-z[:,1]),('except',z[:,3]-z[:,1]),('path_interaction',z[:,4]-z[:,2]-z[:,3]+z[:,1])]:
  for group,g in [('all',y>=0),('correct',good),('wrong_same',~good&same),('wrong_other',~good&~same),('miss',~h[:,0]&v),('hit',h[:,0]&v),('oov',~v)]:
   ds=d[g];u=y[g];loo=[ds[u!=j].mean()for j in np.unique(u)]if len(np.unique(u))>1 else [np.nan];row=[k+1,group,name,len(ds),*ci(ds,u),100*(ds>0).mean(),100*(ds<0).mean(),min(loo),max(loo)];rows.append(row)
   if group=='all' or (group.startswith('wrong') and name=='DD'):print(k+1,group,name,np.round(row[4:9]+row[-2:],3))
if len(rows)>1:table(A/'channels.csv',rows)
