from audit import *
rows=[['split','arm','cut','part','delta','lo','hi','wins','classes','gross_up','gross_down']]; counts=[['split','arm','cut','n','positive_dominance','positive_but_loses','negative_dominance','negative_but_wins','pairs','hits','nonempty_to_zero','zero_to_nonempty']]
for k in (0,1):
 z=np.load(A/f'p683{k}.npz');p=np.load(A.parent/'P643'/f'd651{k}.npz');v=z['v'];y=z['y'];r=abs(v[:,:,k,0]-p['v'][:,[0,1,5],0].T);print('replay',r.max(),max(z['checks']));assert r.max()<2e-5 and max(z['checks'])<2e-5 and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx'])
 for i,name in [(1,'P376'),(2,'FP')]:
  for j,limit in enumerate(['all','200']):
   a=v[0,:,j];c=v[i,:,j];u=1/a[:,1];w=1/c[:,1];ap=c[:,0]-a[:,0];den=.5*(w-u)*(a[:,2]+c[:,2]);parts=(c[:,5:12]-a[:,5:12])*(.5*(w+u))[:,None];assert abs(parts.sum(1)+den-ap).max()<1e-10
   pos=(c[:,12]>=0)&(c[:,13]>0);neg=(c[:,12]<0)&(c[:,13]<=0);h=c[:,3]-a[:,3]
   row=[k+1,name,limit,len(y),sum(pos),sum(pos&(ap< -1e-10)),sum(neg),sum(neg&(ap>1e-10)),sum(c[:,4]-a[:,4]),sum(h),sum((a[:,3]>0)&(c[:,3]==0)),sum((c[:,3]>0)&(a[:,3]==0))];counts.append(row)
   if j:print('dominance',row)
   for tag,x in zip(['ap','den','num','1','2-5','6-16','17-50','51-200','201+','edge','head200'],[ap,den,parts.sum(1),*parts.T,parts[:,:5].sum(1)]):
    line=[k+1,name,limit,tag,*ci(x*100,y)];rows.append(line)
    if tag in ['ap','head200','den','edge'] and (j or tag not in ['den','edge']):print(*line[:4],np.round(line[4:7],4))
table(A/'results683.csv',rows);table(A/'dominance683.csv',counts)
