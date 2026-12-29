from audit import *
x=np.zeros((83,32,2,32));rows=[['scale','ranks','pairs_net','delta_hit','gross_gain','gross_loss','net','low','high','wins','nc','up','down']];y=np.arange(83).repeat(32)
for k in range(2):
 z=np.load(A/f'p682r{k}.npz');s=np.load(A/f'p682s{k}.npz');w=np.load(A/f'p682w{k}.npz');assert np.array_equal(z['ids'],s['ids']) and np.array_equal(z['v'][:,:,:2],s['v'][:,:,:2]);v=z['v'][:,:,2:].reshape(len(z['v']),2,6,5)
 assert abs((z['v'][:,:,1]-z['v'][:,:,0])-(v[:,:,:,2]-v[:,:,:,3]).sum(2)).max()<1.e-12
 for o in [s,w]:
  a=o['v'];assert np.array_equal((v[:,:,:,0]-v[:,:,:,1]).sum(2),a[:,:,2]+a[:,:,6]-a[:,:,4]-a[:,:,8])
 x[z['ids']]=z['v'].reshape(-1,32,2,32)
for i,name in enumerate(['raw','affine']):
 v=x[:,:,i,2:].reshape(-1,6,5);print(name)
 for j,band in enumerate(['1','2-5','6-16','17-50','51-200','201+','1-16','1-50','1-200','all']):
  if j<6:a=v[:,j]
  else:
   h=[3,4,5,6][j-6];a=v[:,:h].sum(1);a[:,4]=v[:,h-1,4]
  r=[name,band,int((a[:,0]-a[:,1]).sum()),int(a[:,4].sum()),a[:,2].mean()*100,-a[:,3].mean()*100,*ci((a[:,2]-a[:,3])*100,y)];rows.append(r);print(*r[1:4],np.round(r[6:9],6))
table(A/'results682r.csv',rows)
