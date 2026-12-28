from audit import *
i,j=np.triu_indices(32,1)
rows=[['ext','group','filter','test','n','covered_n','mass','acc','lo','hi','DD','dDD','L','H']]
def check(k,h,y,ap,names,nonliteral,r):
 parts=[];bidden=np.isin(h,names) if nonliteral else np.zeros_like(h,bool)
 for c in np.unique(y):
  idx=np.flatnonzero(y==c);p=h[idx];a=p[:,i];b=p[:,j];mask=~(bidden[idx][:,i]|bidden[idx][:,j]);q,u=np.where(mask)
  code=(np.minimum(a,b)*32875+np.maximum(a,b))[mask].astype('i4');unique,rank=np.unique(code,return_inverse=True)
  parts.append((idx[q].astype('i4'),unique,rank.astype('i4'),a[mask]<b[mask],int(c)))
 keys=np.unique(np.concatenate([p[1] for p in parts]));aa,bb=divmod(keys,32875)
 def vote(z,c):
  ids,_,rank,sign,_=parts[c];v=(z[aa[loc[c]],c]-z[bb[loc[c]],c]).astype(float)[rank];v=np.sign(v);den=np.bincount(ids,abs(v),minlength=len(y));return np.divide(v,den[ids],out=np.zeros_like(v),where=den[ids]>0)
 loc=[np.searchsorted(keys,x[1]) for x in parts];assert np.array_equal(np.unique(y),np.arange(len(parts)))
 count=np.zeros(len(keys),'i4');
 for ix in loc:count[ix]+=1
 for test in ['mean','cross']:
  vals=[]
  for train,ev in ([(ap.mean(0),ap.mean(0))] if test=='mean' else [(ap[0],ap[1]),(ap[1],ap[0])]):
   agg=np.zeros(len(keys));by=[]
   for c,(ids,key,rank,sign,_) in enumerate(parts):
    val=np.bincount(rank,vote(train,c),minlength=len(key));val=np.sign(val);agg[loc[c]]+=val;by.append(val)
   stats=np.zeros((len(y),3))
   for c,(ids,key,rank,sign,_) in enumerate(parts):
    ww=vote(ev,c);rest=(agg[loc[c]]-by[c]);pref=np.sign(rest)*(abs(rest)>1.e-12);cov=(count[loc[c]]>1)[rank];mag=np.abs(ww)*cov
    for col,x in enumerate([mag,mag*(1+np.sign(ww)*pref[rank])*.5,mag*(1+np.sign(ww)*(2.*sign-1))*.5]):stats[:,col]+=np.bincount(ids,x,minlength=len(y))
   vals.append(stats)
   # Explicitly exclude each target class and compare to the subtraction path.
   for c,cols in enumerate(loc):
    ix=np.linspace(0,len(cols)-1,min(101,len(cols)),dtype=int);target=cols[ix];direct=np.zeros(len(ix))
    for u,keys_u in enumerate(loc):
     if u==c:continue
     at=np.searchsorted(keys_u,target).clip(max=len(keys_u)-1);yes=keys_u[at]==target
     direct[yes]+=by[u][at[yes]]
    assert np.allclose(direct,agg[target]-by[c][ix],atol=1e-11,rtol=1e-12)
  data=np.stack(vals);den=data[:,:,0];ok=(den>0).all(0);assert (den<=1.00001).all()
  scores=np.divide(data[:,:,1:],den[:,:,None],out=np.zeros_like(data[:,:,1:]),where=(den>0)[:,:,None]).mean(0)*100
  for name,mask in [('all',r==r),('deep',r>512)]:
   use=mask&ok;pred,dd=scores[use].T;effect=ci(pred-dd,y[use]);stat=ci(pred,y[use]);row=[k+1,name,'nonliteral' if nonliteral else 'all',test,int(mask.sum()),int(use.sum()),100*den[:,mask].mean(),*stat[:3],dd.mean(),*effect[:3]];rows.append(row);print(*row[:4],np.round(row[4:],3),flush=True)
for k in (0,1):
 a=np.load(A.parent/f'P301/{k}.npz');b=np.load(A.parent/f'P302/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(a['y'],b['y']);assert len(r)==len(a['y'])
 for skip in (False,True):check(k,a['h'],a['y'],b['ap'].astype('f8'),a['w'],skip,r)
table(A/'equal_votes.csv',rows)

