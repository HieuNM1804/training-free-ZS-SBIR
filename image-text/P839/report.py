from pathlib import Path
import hashlib,numpy as np,csv,json
out=[['split','match','cases','matched','classes','controls','effective_controls','difference','lo','hi','base_diff','rank_log2_diff','case_gain','control_gain']]
for k in (0,1):
 def read(d,f):
  p=Path('..')/d;h=json.loads((p/'manifest.json').read_text());assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h.get('sha256',h)[f];return np.load(p/f)
 z=read('P808',f'p825{k}.npz');v=read('P376',f'{k}.npz');a=z['detail'];q=z['ids'].ravel();y=z['y'].repeat(2);s=z['src'].repeat(2);r=v['ranks'][q,2];assert np.array_equal(y,v['y'][q]) and np.array_equal(a[:,6],(r>0)&(r<=32));b=100*a[:,0];d=100*a[:,3]-b;L=np.log2(r.clip(1));i=np.flatnonzero(a[:,5]);j=np.flatnonzero((a[:,4]>=0)&(r>32)&(a[:,7]==0));n=y.max()+1
 for name in ['AP_rank','AP']:
  diff=lambda x:x[i,None]-x[j];m=(diff(y)==0)&(s[i,None]!=s[j])&(abs(diff(b))<=5)
  if name=='AP_rank':m&=abs(diff(L))<=1
  ok=m.any(1);M=m[ok]/m[ok].sum(1,keepdims=True);I=i[ok];c=M.sum(0);g=lambda x:x[I]-M@x[j];idx=np.random.default_rng(42).integers(n,size=(10000,n));t=np.bincount(y[I],weights=g(d),minlength=n)[idx].sum(1);w=np.bincount(y[I],minlength=n)[idx].sum(1);row=[k+1,name,len(i),len(I),len(set(y[I])),sum(c>0),c.sum()**2/(c@c),g(d).mean(),*np.percentile(t[w>0]/w[w>0],[2.5,97.5]),g(b).mean(),g(L).mean(),d[I].mean(),(M@d[j]).mean()];print(*row);out.append(row)
with open('matched.csv','w',newline='')as f:csv.writer(f).writerows(out)
