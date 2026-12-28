from audit import *
rows=[['ext','group','metric','n','available','positive','negative','diff','lo','hi','wins','classes','gain','loss']];ck=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P531/terms{k}.npz');assert all(np.array_equal(a[z],b[z])for z in ('idx','y','w','qsha'));y=a['y'];w=a['w'];v=a['v'].astype(float);r=v[:,0];h=(v[:,1]<=32)*100.;f=(v[:,2]<=32)*100.;j=np.argmax(w[:,None]==a['words'][None],1);u=np.arange(len(y));g=w>=0
 c=[float(a['err']),int((h[u,j][g]!=100*b['hit'][g,5]).sum()),int(np.abs(v[u,1,j][g]-b['ranks'][g,5]).max()),int(np.abs(r[u,j][g]-b['ranks'][g,0]).max())];print('checks',k,c);ck.append(c);assert c[0]<1e-5 and max(c[1:])==0
 old=np.load(A.parent/f'P526/terms{k}.npz');assert np.array_equal(a['words'],old['words']) and np.array_equal(r,old['v'][:,0]);prev=100.*(old['v'][:,1]<=32)
 for tag,lo,hi in [('near',32,512),('deep',512,32875),('tight',512,32875)]:
  ok=(r>lo)&(r<=hi);eligible=np.flatnonzero(g&ok[u,j]);L=[]
  for i in eligible:
   t=j[i];d=abs(np.log(r[:,t]/r[i,t]));pool=np.where((y!=y[i])&ok[:,t]&(d<=np.log(1.05)+1e-12))[0]
   if tag=='tight':pool=pool[abs(v[pool,3,t]-v[i,3,t])<=.25]
   if not len(pool):continue
   pool=pool[d[pool]<=np.sort(d[pool])[min(9,len(pool)-1)]+1e-12];L.append((i,t,pool))
  for name,col in [('replay',h),('frozen',f),('interaction',h-f),('flip',100.*(v[:,4]>0)),('log_rank',np.log(r/v[:,1])),('base_margin',v[:,3]),('vs526',h-prev),('initial',v[:,6]),('cutgap',v[:,10])]:
   x=np.array([col[i,t] for i,t,pool in L]);z=np.array([col[pool,t].mean()for i,t,pool in L]);label=np.array([y[i]for i,t,pool in L]);row=[k+1,tag,name,len(L),len(eligible),x.mean(),z.mean(),*ci(x-z,label)];rows.append(row);print(k+1,tag,name,np.round(row[3:10],3))
table(A/'matched.csv',rows);(A/'checks.json').write_text(json.dumps(ck))
