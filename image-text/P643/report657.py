from audit import *
rows=[['ext','cut','part','delta_pp','lo','hi','wins','gross_up','gross_down']]
for k in (0,1):
 z=np.load(A/f'd657{k}.npz');p=np.load(A/f'd652{k}.npz');x=z['v'];y=z['y'];nc=len(np.unique(y));assert all(np.array_equal(z[t],p[t])for t in ['idx','y']);assert np.isfinite(x).all()
 for i,dep in enumerate(['all','200']):
  v=x[:,i];o=p['v'][:,[0,5]];err=abs(v[:,:2]-o[:,:,3*i]).max();print('replay',k+1,dep,err);assert err<2e-5 and np.array_equal(v[:,2:4],o[:,:,3*i+1])
  c=v[:,5:];d=v[:,1]-v[:,0];assert abs(d-v[:,4]-c.sum(1)).max()<1e-10 and abs(c[np.arange(len(y)),y]).max()==0
  chosen=np.zeros_like(d);sham=chosen.copy();paired=[]
  for j in np.unique(y):
   ix=np.where(y==j)[0];assert len(ix)==40
   labels=[]
   for fold in range(2):
    train=ix[fold::2];test=ix[1-fold::2];m=c[train].mean(0);a=abs(m).argmax();labels.append(a);chosen[test]=c[test,a];sham[test]=c[test].sum(1)/(nc-1)
   paired.append(labels[0]==labels[1])
  print('half agreement',sum(paired),nc)
  for label,term in [('ap',d),('count_remainder',v[:,4]),('shared_ordinals',c.sum(1)),('other_half',chosen),('other_half_minus_uniform',chosen-sham),('rest',d-chosen)]:
   r=ci(100*term,y);rows.append([k+1,dep,label,*r[:4],*r[5:]]);print(label,np.round(r[:4],4))
table(A/'results657.csv',rows)
