from audit import *
rows=[['ext','factor','min','max','query','matched','classes','new','new_matched','sham','delta','lo','hi','log2adv','loglo','loghi']]
for k in (0,1):
 a=np.load(A/f'{k}.npz');q=a['rank'].astype('i4');y=a['y'];word=a['w'];i=np.arange(len(y));r=q[i,0,y];h=a['hit']
 assert np.array_equal(h,np.load(A.parent/f'P468/{k}.npz')['hit']);assert np.array_equal((q[i,1,y]<=32)&(word>=0),h[:,1])
 b=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];assert all(np.array_equal((r>t)&(word>=0),b>t)for t in (32,512))
 for mul in (1.05,2):
  for l,u in [(512,32875),(32,512)]:
   targets=i[(r>l)&(r<=u)&(word>=0)];own=[];sham=[];labels=[]
   for j in targets:
    old,new=q[:,0,y[j]],q[:,1,y[j]];mask=(y!=y[j])&(old>l)&(old<=u)&(np.maximum(old,r[j])<=mul*np.minimum(old,r[j]));c=i[mask];c=c[np.argsort(abs(np.log(old[c]/r[j])),kind='stable')[:10]]
    if len(c):
     v=np.stack([100*(new<=32),np.log2(old/new)],1);own.append(v[j]);sham.append(v[c].mean(0));labels.append(y[j])
   z=np.array(own)-sham;row=[k+1,mul,l,u,len(targets),len(z),len(set(labels)),h[targets,1].sum(),np.sum(own,axis=0)[0]/100,np.sum(sham,axis=0)[0]/100,*ci(z[:,0],np.array(labels))[:3],*ci(z[:,1],np.array(labels))[:3]];print(np.round(row,3));rows.append(row)
table(A/'matched.csv',rows)
