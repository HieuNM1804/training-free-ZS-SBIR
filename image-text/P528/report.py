from audit import *
rows=[['ext','group','metric','n','available','positive','negative','diff','lo','hi','wins','classes','gain','loss']];ck=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P525/terms{k}.npz');assert all(np.array_equal(a[z],b[z])for z in ('idx','y','w','qsha'));y=a['y'];w=a['w'];v=a['v'].astype(float);r=v[:,0];h=(v[:,1]<=32)*100.;f=(v[:,2]<=32)*100.;j=np.argmax(w[:,None]==a['words'][None],1);u=np.arange(len(y));g=w>=0
 ref=np.load(A.parent/f'P526/terms{k}.npz');assert np.array_equal(ref['v'][:,0],r) and np.array_equal(a['words'],ref['words']) and np.array_equal(a['y'],ref['y'])
 c=[float(a['err']),int(np.abs(r[u,j][g]-b['ranks'][g,0]).max())];assert c[0]<1e-5 and c[1]==0;ck.append(c)
 mask=(r[u,j]>512)&g;deep=h[u,j][mask];print('deep count',k,mask.sum(),deep.sum()/100,'p525',b['hit'][mask,1].sum(),'frozen',f[u,j][mask].sum()/100)
 for tag,lo,hi in [('near',32,512),('deep',512,32875)]:
  ok=(r>lo)&(r<=hi);eligible=np.flatnonzero(g&ok[u,j]);L=[]
  for i in eligible:
   t=j[i];d=abs(np.log(r[:,t]/r[i,t]));pool=np.where((y!=y[i])&ok[:,t]&(d<=np.log(1.05)+1e-12))[0]
   if not len(pool):continue
   pool=pool[d[pool]<=np.sort(d[pool])[min(9,len(pool)-1)]+1e-12];L.append((i,t,pool))
  for name,col in [('replay',h),('frozen',f),('interaction',h-f),('flip',100.*(v[:,4]>0)),('log_rank',np.log(r/v[:,1])),('base_margin',v[:,3])]:
   x=np.array([col[i,t] for i,t,pool in L]);z=np.array([col[pool,t].mean()for i,t,pool in L]);label=np.array([y[i]for i,t,pool in L]);row=[k+1,tag,name,len(L),len(eligible),x.mean(),z.mean(),*ci(x-z,label)];rows.append(row);print(k+1,tag,name,np.round(row[3:10],3))
table(A/'matched.csv',rows);(A/'checks.json').write_text(json.dumps(ck))
