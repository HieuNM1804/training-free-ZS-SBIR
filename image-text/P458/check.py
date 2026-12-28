from audit import *
rows=[['split','subset','band','method','targets','matched','classes','win','lo','hi','sham','diff','dlo','dhi','top32','top32_null']]
for k in (0,1):
 a=np.load(A/f'rank{k}.npz'); ref=np.load(A.parent/f'P376/{k}.npz');x=a['res'].astype('i4');y=a['y'];w=a['w'];i=np.arange(len(y));c=(w>=0);m=json.loads((A.parent/f'P308/{k}encoded.json').read_text());assert str(a['qsha'])==m['qsha'] and str(a['model'])==m['model']
 assert np.array_equal(y,ref['y']) and np.array_equal(w,ref['w']);rank=x[i,y,0];rr=ref['ranks'][:,0];print(k,len(y),str(a['neighbors'])[:12],c.sum(),((rank!=rr)&c).sum(),np.max(abs(rank[c]-rr[c])))
 assert np.max(abs(rank[c]-rr[c]))<=2 and all(np.array_equal(rank[c]>j,rr[c]>j)for j in [32,512]); assert np.all((x[:,:,2:4]>=0)&(x[:,:,2:4]<=64))
 for subset in ('all','noPilot','exact'):
  use=np.ones_like(c);pilot=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['indices']
  if subset=='exact':use[c&(rank!=rr)]=False
  if subset=='noPilot':use[pilot]=False
  for left,right in [(512,32875),(32,512)]:
   target=i[use&c&(rank>left)&(rank<=right)]; own=[];sh=[];ys=[]
   for h in target:
    r=x[:,y[h],0];pos=x[:,y[h],1];valid=(r==pos)&(r<=32859)&(r>left)&(r<=right)&use
    if not valid[h]:continue
    j=i[valid&(y!=y[h])&(20*np.maximum(r,r[h])<=21*np.minimum(r,r[h]))];j=j[np.argsort(abs(np.log(r[j]/r[h])),kind='stable')[:10]]
    if not len(j):continue
    def view(l):
     b=x[l,y[h]];return np.stack([b[...,2]/64,b[...,3]/64,b[...,4]<=32],-1)
    own.append(view(h));sh.append(view(j).mean(0));ys.append(y[h])
   o=100*np.array(own);s=100*np.array(sh);ys=np.array(ys)
   for col,method in enumerate(['orthogonal','raw']):
    row=[k+1,subset,left,method,len(target),len(o),len(set(ys)),*ci(o[:,col],ys)[:3],s[:,col].mean(),*ci(o[:,col]-s[:,col],ys)[:3],o[:,2].mean(),s[:,2].mean()];rows.append(row);print(*row[:7],np.round(row[7:],3))
table(A/'test.csv',rows)
