from audit import *
rows=[['split','arm','mAP','change','low','high','wins','classes','up','down','changes','AP_improved','AP_lost']];parts=[['split','best_oracle_group','n','contribution_pp','mean_gap','mean_mass_moved']];passed=[]
for k in (0,1):
 z=np.load(A/f'p697{k}.npz');p=np.load(A.parent/'P683'/f'p683{k}.npz');x=z['v'];y=z['y'];a=x[:,:32]*100;gap=x[:,32:64];u=x[:,67:];ids=x[:,64:67].astype(int);s=np.arange(len(x));o=a.argmax(1);b=a[:,0];best=a[s,o];e=abs(b/100-p['v'][0,:,k,0]);print('replay',e.max(),'dot',max(z['checks']));assert e.max()<2e-5 and max(z['checks'])<1e-10 and np.array_equal(p['idx'],z['idx']) and np.array_equal(y,p['y']) and np.isfinite(x).all() and u.shape==gap.shape and a.shape==u.shape
 for name,j in [('upper',o),('natural',ids[:,0]),('native',ids[:,1]),('FP',ids[:,2]),('uniform_other',None)]:
  v=a[s,j] if j is not None else a[:,1:].mean(1);d=v-b; r=[k+1,name,v.mean(),*ci(d,y),np.count_nonzero(j) if j is not None else len(y),sum(d>1e-8),sum(d< -1e-8)];rows.append(r);print(name,np.round(r[2:6],4),r[10:]);
  if name!='uniform_other':passed.append(r[3]>4 if name=='upper' else r[3]<1.5)
 t=gap[s,o];mass=u[:,0]-u[s,o];assert np.all(t>=0)
 for label,w in [('none',o==0),('2-4',(o>0)&(o<4)),('5-16',(o>=4)&(o<16)),('17-32',o>=16),('up_to_0.1',(t<=.1)&(o>0)),('0.1_to_1',(t>.1)&(t<=1)),('above_1',t>1)]:
  r=[k+1,label,int(w.sum()),((best-b)*w).mean(),t[w].mean() if w.any() else 0,mass[w].mean() if w.any() else 0];parts.append(r);print(label,r[2],np.round(r[3:],4))
table(A/'results697.csv',rows);table(A/'parts697.csv',parts);print('proceed',all(passed))
