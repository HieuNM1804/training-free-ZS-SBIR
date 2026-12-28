from audit import *
rows=[['ext','subset','method','n','acc','lo','hi','vsDD','low','high','vsShuffle','L','H']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');ix=m['indices'];q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][ix];a=np.load(A.parent/f'P302/{k}.npz');names=np.load(A.parent/f'P301/{k}.npz')['w'];assert np.array_equal(y,a['y'][ix]) and np.array_equal(y,q['y'][ix]);ids=z['ids'];s=z['s'];assert np.isfinite(s).all() and (s[:,-1]>=0).all();print('fixed points',sum(z['perm']==np.arange(22)))
 ap=a['ap'][:,ids,y[:,None]].astype(float);d=ap[:,:,::2]-ap[:,:,1::2];keep=~np.isin(ids,names).reshape(len(y),16,2).any(2)
 for g,mask in [('deep',r[:,0]>512),('covered',r[:,0]>0),('all',y>=0),('deep_no_name',r[:,0]>512),('all_no_name',y>=0)]:
  weight=np.abs(d[::-1])*(keep if g.endswith('_name') else 1);den=weight.sum(-1);good=mask&(den>0).all(0);assert good.any();vals=50*(1+(np.sign(d[:,good,None,:])*np.sign(s[None,good])*weight[:,good,None,:]).sum(3)/den[:,good,None]).mean(0)
  for j,method in enumerate(['paired','shuffle','cls','patch','DD']):
   u=vals[:,j];stat=lambda v:ci(v,y[good])[:3];out=[k+1,g,method,good.sum(),*stat(u),*stat(u-vals[:,4]),*stat(u-vals[:,1])];rows.append(out)
   if g=='deep' or j==0:print(k+1,g,method,np.round(out[3:],3))
table(A/'accuracy.csv',rows)
