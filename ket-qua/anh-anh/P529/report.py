from audit import *
rows=[['ext','group','metric','contrast','n','effect','lo','hi','wins','classes','gain','loss']];chk=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P525/terms{k}.npz');y=a['y'];assert all(np.array_equal(a[c],b[c]) for c in ('y','idx','psha','qsha','w'));ix=[0,1,3,4,6];er=abs(a['scores'][:,:,ix]-b['scores'][:,:,ix]);assert er.max()<.0001 and np.array_equal(a['hit'][:,ix],b['hit'][:,ix]);chk.append([float(er.max()),float(a['err'].max())]);print('common',chk[-1]);r=a['ranks'][:,0];v=a['scores'][:,k].astype(float)*100;t,w,m,c=a['detail'].transpose(1,0,2).astype(float);h=a['hit'].astype(float)*100
 for name,g in [('near',(r>32)&(r<=512)),('deep',r>512)]:
  g=g&(a['w']>=0);print(k,name,g.sum(),'AP',np.round(v[g].mean(0),2),'hit',h[g].sum(0)/100)
  for tag,z in [('AP',v),('hit',h),('target',t-m),('winner',w-m),('cut',c-m),('net',t-c)]:
   inc=(z[:,3]-z[:,0]+z[:,1]-z[:,2])/2;dec=z[:,1]-z[:,0]-inc
   for role,x in [('positive',inc),('negative',dec),('interaction',z[:,1]-z[:,3]-z[:,2]+z[:,0]),('winner-v-neighbor',z[:,1]-z[:,5]),('winner-v-name',z[:,1]-z[:,3])]:
    row=[k+1,name,tag,role,int(g.sum()),*ci(x[g],y[g])];rows.append(row)
    if name=='deep' and role in ['positive','negative','winner-v-neighbor']:print(tag,role,np.round(row[5:8],3))
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(chk))
