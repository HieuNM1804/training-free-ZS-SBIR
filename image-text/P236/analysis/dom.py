from report import *
def summarize(k):
 p=R/str(k);n,y,x,h,v,ids,t=read(k);src=np.load(p/'source.npz');py=src['py'];index=src['src'].astype(int);a=np.load(p/'dominance.npz')['a'];assert np.array_equal(a[:,0],np.arange(len(y))) and np.array_equal(t[:,6],a[:,1]);assert a[:,4].max()<1e-6 and np.isfinite(a).all();assert np.allclose(a[:,5:7],a[:,7:9]*a[:,9:11]*a[:,22,None],rtol=3e-6,atol=1e-10);assert np.allclose(a[:,17]*a[:,18],a[:,20],atol=1e-9);assert np.allclose(a[:,17]*a[:,19],a[:,13],atol=1e-9)
 ok=a[:,3]==1;blank=x[:,6,4]==0;assert (ok==(py[t[:,6]]==y)).all();comp=a[:,2].astype(int);assert ((py[comp]==y)!=ok).all()
 margin=a[:,5]-a[:,6];word=a[:,20]-a[:,13];rev=(margin>1.2e-7)&(margin-word < -1.2e-7);angles=a[:,7]-a[:,8];diff=a[:,15]!=a[:,16];same=(a[:,15,None]==ids[:,0,:]);vocab=words();first10=same.any(1);q1=same[:,0];clear=ok&(x[:,6,4]>=100);missing=~h[:,0]&v;out={}
 for key,mask in [('ok',ok),('fail',~ok),('blank',blank),('other_wrong',~ok&~blank),('ok100',clear),('ok_miss',clear&missing),('blank_miss',blank&missing)]:
  f=lambda v: float(np.mean(v[mask])*100);m=lambda v:float(np.median(v[mask]));names=np.array([vocab[i] if i>=0 else ''for i in np.arange(len(vocab))]);target=np.array(n)[y];literal=(names[a[:,15].astype(int)]==target);clash=(names[a[:,15].astype(int)]==np.array(n)[py[t[:,6]]]);
  out[key]=dict(n=int(mask.sum()),qtop1=f(q1),qtop10=f(first10),outside=f(~first10),strong=f(a[:,11]>.5),median=m(a[:,11]),opp=m(a[:,12]),share=f(rev),diff=f(diff),angle=f(angles<0),anglen=int((mask&(angles<0)).sum()),norm=f(a[:,9]>a[:,10]),literal=f(literal),clash=f(clash),top10_rev=f(first10&rev),outside_rev=f(~first10&rev),q1rev=f(q1&rev),margin=m(margin),topprob=m(a[:,17]),posprob=m(a[:,18]),nontop=f(~q1&rev))
 def by_source(mask):return np.bincount(index[mask],minlength=len(py))
 g=by_source(clear);b=by_source(blank);u=(g>0)&(b>0);out['paired_n']=int(u.sum());out['paired']={}
 for key,metric in [('single',a[:,11]),('outside',~first10),('top1',q1),('reversal',rev),('different',diff),('angle',angles<0)]:
  def mean(mask,num):return np.bincount(index[mask],weights=metric[mask].astype(float),minlength=len(py))[u]/num[u]
  aa=mean(clear,g);bb=mean(blank,b);v0=bb-aa;_,z=np.unique(py[u],return_inverse=True);nc=z.max()+1;w=np.random.default_rng(42).multinomial(nc,np.full(nc,1/nc),10000).astype(float);ci=np.quantile(w@np.bincount(z,weights=v0)/(w@np.bincount(z)),[.025,.975]);out['paired'][key]=np.round(np.array([aa.mean(),bb.mean(),v0.mean(),*ci])*100,4).tolist()
 out['raw_diff']=float(a[:,4].max());out['ties']=int((a[:,4]>0).sum());(p/'dominance.json').write_text(json.dumps(out,indent=1));print(k,out['ok100'],out['blank'],out['paired_n'],out['paired'],out['ties'],out['raw_diff']);return out
if __name__=='__main__':
 for j in range(44):
  logs=json.loads(remote("print(json.dumps([[(p/'log').read_text()[-340:],(p/'dominance.npz').exists()]for p in [Path('/kaggle/working/cause236u')/str(k)for k in (0,1)]]))"));print(time.ctime(),[x[0][-65:]for x in logs],flush=True)
  if any('Error' in t for t,_ in logs):print(logs);break
  if all(ok for _,ok in logs):break
  time.sleep(18)
 for k,(_,ok) in enumerate(logs):
  if ok:get(f'/kaggle/working/cause236u/{k}/dominance.npz',R/str(k)/'dominance.npz');summarize(k)
