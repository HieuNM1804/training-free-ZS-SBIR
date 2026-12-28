from audit import A,ci,table,np
rows=[['split','mode','n','basis','comparison','contrast','lo','hi','wins','classes','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');ref=np.load(A.parent/f'P363/{k}.npz'); y=z['y'];n=len(y)
 assert np.array_equal(ref['y'],y) and np.array_equal(ref['side'],z['side'])
 sel=ref['values'][:,20:].reshape(n,2,2).astype(bool).all(1).all(1)
 for mode,mask in [('both',sel),('outside',~sel)]:
  q=z['contrib'][mask]*100
  for name,m in [('real',q[:,0]),('perm',q[:,1]),('real-perm',q[:,0]-q[:,1])]:
   a=m[:,2:].sum(1)-m[:,:2].sum(1)
   for tag,v in [('all',a[:,0]),('100',a[:,1]),('100-all',a[:,1]-a[:,0])]:
    if mode=='outside' and tag!='all':continue
    r=ci(v,y[mask]);rows.append([k+1,mode,sum(mask),name,tag,*r]);print(k+1,mode,sum(mask),name,tag,np.round(r[:3],3))
table(A/'matched.csv',rows)
