from audit import *
rows=[['ext','group','filter','agree','n','DD','bound','repeated_mass','opposed_mass','distinct','pairs']]
def measure(h,ap,y,nonliteral,agree):
 i,j=np.triu_indices(32,1);allkeys=[];allweights=[];acc=[]
 for b in range(0,len(h),256):
  s=slice(b,b+256);z=h[s];v=ap[:,z,y[s,None]].astype(float);d=v[:,:,i]-v[:,:,j];g=d.mean(0)
  if agree:g*=d[0]*d[1]>0
  if nonliteral is not None:
   ok=~np.isin(z,nonliteral);g*=ok[:,i]&ok[:,j]
  den=abs(g).sum(1);valid=den>0;g=g[valid]/den[valid,None];z=z[valid];acc.extend(np.maximum(g,0).sum(1))
  a=z[:,i];c=z[:,j];key=np.minimum(a,c)*32875+np.maximum(a,c);w=g*np.where(a<c,1,-1);ok=w!=0;allkeys.append(key[ok].astype('i4'));allweights.append(w[ok])
 key=np.concatenate(allkeys);w=np.concatenate(allweights);del allkeys,allweights
 ii=np.argsort(key);w=w[ii];key=key[ii];del ii
 start=np.r_[0,np.flatnonzero(np.diff(key))+1];counts=np.diff(np.r_[start,len(key)]);up=np.add.reduceat(np.maximum(w,0),start);dn=np.add.reduceat(np.maximum(-w,0),start)
 n=len(acc);mass=up+dn;assert abs(mass.sum()-n)<1e-7
 bound=100*(1-np.minimum(up,dn).sum()/n);assert 50<=bound<=100.000001
 return [n,100*np.mean(acc),bound,100*mass[counts>1].sum()/n,100*mass[(up>0)&(dn>0)].sum()/n,len(start),len(key)]
for k in (0,1):
 a=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];h=a['h'];ap=z['ap'];y=a['y'];assert np.array_equal(y,z['y']);assert h.shape==(len(y),32)
 for group,I in [('deep',r>512),('all',r==r)]:
  for mode,remove in [('all',None),('nonliteral',a['w'])]:
   for agree in (False,True):
    res=measure(h[I],ap,y[I],remove,agree);print(k+1,group,mode,agree,np.round(res[:5],3),flush=True);rows.append([k+1,group,mode,agree,*res])
table(A/'bounds.csv',rows)
