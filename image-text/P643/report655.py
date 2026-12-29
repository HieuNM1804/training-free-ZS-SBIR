from audit import *
gates=[]
rows=[['split','metric','term','mean_pp','lo','hi','wins','gross_up','gross_down']]
for k in (0,1):
 z=np.load(A/f'd655v{k}.npz');u=np.load(A/f'd652{k}.npz');a=np.load(A/f'd653v{k}.npz');x=z['v'];y=z['y'];q=u['v'][:,[0,5]]
 assert np.isfinite(x).all() and all(np.array_equal(z[t],l[t]) for t in ['idx','y'] for l in [a,u]);assert max(z['checks'])<2e-5
 assert np.max(abs(x[:,[0,3],:3]-q[:,:,[0,3,4]]))<2e-5
 assert abs(x[:,3,3]-x[:,0,3]-a['v'][:,1,4]).max()<1e-10
 assert max(z['errors'])<1e-5 and z['audit'][:,:,4].max()<1e-5 and (z['audit'][:,:,1]>0).all()
 assert np.array_equal(x[:,[0,3]],np.load(A/f'd654v{k}.npz')['v'][:,[0,3]])
 delta=ci(100*(x[:,2,k]-x[:,0,k]),y);tail=ci(100*(x[:,2,3]-x[:,0,3]),y);passed=(delta[0]>=1.5 and delta[1]>0 and (k or tail[1]>0));gates.append(bool(passed))
 print('Split, means, gain, retained tail, pass:',k+1,np.round(x[:,:,k].mean(0)*100,5),np.round(delta[:4],5),np.round(tail[:3],5),bool(passed))
 for i,m in enumerate(['all','200','hits','retained_tail']):
  d,r,s,f=x[:,:,i].T*(100 if i!=2 else 1);norm=(r-d+f-s)/2;direction=(s-d+f-r)/2;assert abs(f-d-norm-direction).max()<1e-10
  for n,c in [('norm',norm),('direction',direction),('contrast',norm-direction),('interaction',f-r-s+d),('norm_alone',r-d),('direction_alone',s-d)]:
   v=ci(c,y);rows.append([k+1,m,n,*v[:4],*v[5:]]);
   if i==k:print(k+1,m,n,np.round(v[:4],4))
table(A/'results655.csv',rows)

print('Pass both',all(gates))
