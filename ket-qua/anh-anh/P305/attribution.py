from audit import *
r=A.parent
rows=[['split','role','set','n','baseAP','actualAP','mAP_contribution','oracle32_mass','oracle32_share']]
for k in (0,1):
 d=A/'latent305a'/str(k);m,y,x=read(d);ids=m['indices'];files=sorted(d.glob('part*.npz'));z=np.vstack([np.load(f)['tokens'] for f in files]).reshape(len(y),6,32);w=np.load(r/'P295'/f'eval{k}.npz')['w'][y];h=(z==w[:,None,None]).any(-1);base=h[:,0]
 a=np.load(r/'P294'/f'{k}.npz');m0,y0,u=read(r/'P288/rank288a'/str(k));e=a['x'][ids,list(a['r']).index(32)].astype('f8')*100-u[ids,0];assert np.array_equal(y,y0[ids]);print(k,'mass',e.mean())
 for j,t in enumerate(['DD','marginal','mean','shuffle','frozen','uniform']):
  diff=x[:,j+1,0]-x[:,1,0];valid=w>=0
  for g,s in [('enter',h[:,j]&~base),('leave',base&~h[:,j]),('stay_in',base&h[:,j]),('stay_out',~base&~h[:,j]&valid),('oov',~valid)]:
   if s.any():
    arow=[k+1,t,g,int(s.sum()),x[s,1,0].mean(),x[s,j+1,0].mean(),diff[s].sum()/len(y),e[s].sum()/len(y),100*e[s].sum()/e.sum()];rows.append(arow)
    if j in (1,2):print(t,g,np.round(arow[3:],3))
table(A/'accounting.csv',rows)


