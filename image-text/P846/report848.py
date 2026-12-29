import csv,numpy as np
out=[['split','match','n_pairs','n_queries','weight_pct','own','other','gain','lo','hi','classes']]
for k in range(2):
 f=np.load(f'p846{k}.npz');a=np.load(f'../P302/{k}.npz');r=np.load(f'../P376/{k}.npz');idx=f['ids'].ravel();y=r['y'][idx];w=f['words'][:,32:].astype(int);s=f['stats'][:,4,32:].astype(float);s/=s.std(1,keepdims=True);n=len(y);v=32875
 scores=np.zeros((v,n),np.float32);rank=np.zeros((v,n),np.int16);scores[w,np.arange(n)[:,None]]=s;rank[w,np.arange(n)[:,None]]=np.arange(33,257)
 ap=a['ap'].mean(0)[w,y[:,None]].astype(float);diff=lambda x:x[...,::2]-x[...,1::2];d=diff(ap);d[~(w!=r['w'][idx,None]).reshape(n,-1,2).all(-1)]=0
 cand=np.zeros((3,n,112));avail=np.zeros_like(cand,bool)
 for i,ww in enumerate(w):
  p=rank[ww];z=scores[ww];ok=(p>0)&(y!=y[i]);u=np.arange(33,257)[:,None];near=ok&(p*2>=u)&(p<=u*2)
  for b,cond in enumerate((ok,near,near)):
   m=cond if b==2 else np.repeat(cond[::2]&cond[1::2],2,axis=0);c=m.sum(1);avail[b,i]=(c[::2]*c[1::2])>0;cand[b,i]=diff((m*z).sum(1)/np.maximum(c,1))
 ix=np.random.default_rng(42).integers(max(y)+1,size=(10000,max(y)+1))
 for mode,m,h in zip(['both','both_rank','each_rank'],avail,cand):
  weight=np.abs(d)*m;win=lambda z:50*(np.sign(d)*np.sign(z)+1)*weight;own=win(diff(s));control=win(h);tot=lambda x:np.bincount(y,weights=x.sum(1));den=tot(weight);num=tot(own-control);db=den[ix].sum(1);ci=np.percentile(num[ix].sum(1)[db>0]/db[db>0],[2.5,97.5]);row=[k+1,mode,m.sum(),m.any(1).sum(),100*den.sum()/abs(d).sum(),own.sum()/den.sum(),control.sum()/den.sum(),num.sum()/den.sum(),*ci,(num>0).sum()];print(*row[:2],np.round(row[2:],3));out.append(row)
with open('test848.csv','w',newline='') as g:csv.writer(g).writerows(out)
