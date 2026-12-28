from audit import *
p=A.parent
rows=[['split','group','test','role','n','estimate','lo','hi','wins','C','gain','loss']]
for k in (0,1):
 m,y,x=read(p/f'P350/residual350a/{k}');j=m['indices'];z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');f=np.load(p/f'P302/{k}.npz');ids=z['h'];u=b['ranks'][j];g=u[:,0]
 assert np.array_equal(z['y'],y) and np.array_equal(b['w'][j],z['w']) and np.array_equal(b['y'][j],y) and np.array_equal(f['y'],b['y'])
 old=np.load(p/f'P301/{k}.npz')['h'][j];print('rank matches',k,np.mean(old==ids),np.sum((old!=ids).any(1)));assert (old==ids).mean()>.999
 assert np.isfinite(z['margin']).all() and np.isfinite(z['oracle']).all()
 ap=f['ap'][:,ids,y[:,None]].astype(float).mean(0);d=ap[:,::2]-ap[:,1::2];norm=abs(d).sum(1);good=norm>0
 win=lambda a:50*(1+np.sign(a));pred=np.concatenate([z['margin'],np.ones_like(z['margin'][:,:1])],1);val=(win(pred*d[:,None,:])*abs(d[:,None,:])).sum(2)/np.maximum(norm[:,None],1e-30)
 def add(group,test,role,mask,v):
  line=[k+1,group,test,role,int(mask.sum()),*ci(v[mask],y[mask])];rows.append(line);print(*line[:5],np.round(line[5:8],3))
 roles=['shaped like','next to','that resembles','DD'];hard=(u>32).all(1)
 for group,sel in [('all',good),('miss32',hard&good)]:
  for r,name in enumerate(roles):add(group,'pair',name,sel,val[:,r])
  for r in (1,3):add(group,'shape minus',roles[r],sel,val[:,0]-val[:,r])
 for group,sel in [('2-32',(g>=2)&(g<=32)),('33-512',(g>32)&(g<=512)),('513+',g>512)]:
  for r,name in enumerate(roles[:3]):add(group,'label',name,sel,win(z['oracle'][:,r]))
table(A/'roles.csv',rows)
