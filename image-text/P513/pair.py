from audit import *
for k in [0,1]:
 a=np.load(A.parent/f'P301/{k}.npz');f=np.load(A.parent/f'P302/{k}.npz');y=a['y'];h=a['h'];w=a['w'][y];assert np.array_equal(y,f['y']);u=h[:,0];rng=np.random.default_rng(42);pairs=[];used=set()
 for t in np.unique(u):
  g=rng.permutation(np.flatnonzero(u==t));
  for i in g:
   if i in used or u[i]==w[i]:continue
   for j in g:
    if j in used or w[j]==u[j] or y[j]==y[i]:continue
    z=np.intersect1d(h[i],h[j]);z=z[(z!=w[i])&(z!=w[j])];
    if len(z)<2:continue
    used.update([i,j]);pairs.append((i,j,z));break
 assert len(used)==len(pairs)*2
 ap=f['ap'];rows=[]
 for i,j,z in pairs:
  out=[]
  for t in [0,1]:
   S,R=ap[:,z][:,:,[y[i],y[j]]][[t,1-t]].astype(float);a0=S.argmax(0);b0=S.sum(1).argmax();first=int(np.where(z==u[i])[0][0]);more=[]
   for b in (i,j):
    g=h[b];g=g[(g!=w[i])&(g!=w[j])];more.append(ap[1-t,g[ap[t,g,y[b]].argmax()],y[b]])
   out.append([R[first].mean(),R[b0].mean(),R[a0,[0,1]].mean(),np.mean(more),a0[0]!=a0[1]])
  rows.append([i,j,y[i],y[j],len(z),*np.mean(out,axis=0)])
 v=np.asarray(rows);print(k,v.shape,v[:,4:].mean(0));np.savez_compressed(A/f'pairs{k}.npz',rows=v)
