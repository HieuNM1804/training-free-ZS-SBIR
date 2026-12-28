from audit import *
assert sha(A/'plan.md')=='0a5a642a155aed9304c194535bb42de6cd3af2d8235fb36a61989f02fdbe2328'
rows=[['ext','subset','test','n','value','lo','hi','wins','classes','up','down']]
for k in (0,1):
 z=np.load(A.parent/f'P449/{k}.npz');L=np.load(A.parent/f'P460/logs{k}.npz');s=z['sel'];y=z['y'];w=z['wrong'];Q=L['p'][s].astype(float);C=Q.shape[1];id=np.arange(C);Y=L['y'];T=np.array([np.unique(L['w'][Y==c]).item()for c in id]);J=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['indices']
 assert np.array_equal(y,Y[s]) and np.array_equal(T[y],z['w']) and (w!=y).all()
 for tag,use in [('all',s>=0),('noPilot',~np.isin(s,J))]:
  same=(w[:,None]==w)&use[:,None]&use
  pos=same&(y[:,None]==y)&(z['u'][:,None]!=z['u']);neg=same&(y[:,None]!=y)
  ok=pos.any(1)&neg.any(1)&(T[w]>=0);freq=np.bincount(w[ok],minlength=C);out=[]
  if tag=='all':assert ok.sum()==[673,769][k]
  for i in np.where(ok)[0]:
   j=np.where(neg[i])[0];a=y[i];b=y[j];c=w[i];P=Q[i];R=Q[j];h=R[np.arange(len(j)),b,None];l=P[b,None];u=P[a]*h;v=l*R[:,a,None]
   def win(base,*rivals):
    t=np.stack(np.broadcast_arrays(base,*rivals));return (t[0]==t.max(0))/(t==t.max(0)).sum(0)
   two=win(u,v).mean();both=win(u,v,P[a]*R,P*h,l*R,P*R[:,a,None]);one=win(P[a],l,P)
   if tag=='all':assert abs(two-z['auc'][0,33,i])<1e-6
   mask=(T>=0)&(id!=a)&(id!=c)&(id!=b[:,None]);f=mask*freq
   def ctrl(X,M):return ((X*M).sum(1)/M.sum(1)).mean()
   out.append([two,both[:,c].mean(),ctrl(both,mask),ctrl(both,f),one[:,c].mean(),ctrl(one,mask),P[c]>P[a]])
  X=100*np.array(out).T
  for name,d in zip(['two','actual','uniform','freq','one_real','one_uniform','c_beats','delta','freq_delta','single_delta'],[*X,X[2]-X[1],X[3]-X[1],X[5]-X[4]]):
   row=[k+1,tag,name,len(out),*ci(d,y[ok])];rows.append(row);print(*row[:4],np.round(row[4:7],3))
table(A/'scores.csv',rows)
