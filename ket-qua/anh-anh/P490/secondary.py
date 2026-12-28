from audit import *
rows=[['split','subset','band','method','targets','matched','classes','win','lo','hi','sham','diff','dlo','dhi','top32','top32_null','adv32','lo32','hi32','patch_minus_selective','loPS','hiPS']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz'); ref=np.load(A.parent/f'P376/{k}.npz');x=a['res'].astype('i4');y=a['y'];w=a['w'];i=np.arange(len(y));c=(w>=0);m=json.loads((A.parent/f'P308/{k}encoded.json').read_text());assert str(a['qsha'])==m['qsha'] and str(a['model'])==m['model']
 assert np.array_equal(y,ref['y']) and np.array_equal(w,ref['w']);rank=x[i,y,0];rr=ref['ranks'][:,0];print(k,len(y),str(a['bank'])[:12],c.sum(),((rank!=rr)&c).sum(),np.max(abs(rank[c]-rr[c])))
 prev=np.load(A.parent/f'P458/rank{k}.npz')
 assert np.array_equal(x[:,:,:2],prev['res'][:,:,:2]) and np.array_equal(y,prev['y']) and np.array_equal(w,prev['w'])
 assert all(np.array_equal(rank[c]<=h,rr[c]<=h)for h in (32,512))
 assert np.max(abs(rank[c]-rr[c]))<=2; assert np.all((x[:,:,2:6]>=0)&(x[:,:,2:6]<=64))
 for subset in ('all','noPilot'):
  use=np.ones_like(c);pilot=json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['indices']
  if subset=='noPilot':use[pilot]=False
  for left,right in [(512,32875),(32,512)]:
   target=i[use&c&(rank>left)&(rank<=right)]; own=[];sh=[];ys=[]
   for h in target:
    r=x[:,y[h],0];pos=x[:,y[h],1];valid=(r==pos)&(r<=32859)&(r>left)&(r<=right)&use
    if not valid[h]:continue
    j=i[valid&(y!=y[h])&(20*np.maximum(r,r[h])<=21*np.minimum(r,r[h]))];j=j[np.argsort(abs(np.log(r[j]/r[h])),kind='stable')[:10]]
    if not len(j):continue
    def view(l):
     b=x[l,y[h]];return np.concatenate((b[...,2:6]/64,b[...,6:]<=32),-1)
    own.append(view(h));sh.append(view(j).mean(0));ys.append(y[h])
   o=100*np.array(own);s=100*np.array(sh);ys=np.array(ys)
   for col,method in enumerate(['patch','cls','selective','mlp']):
    row=[k+1,subset,left,method,len(target),len(o),len(set(ys)),*ci(o[:,col],ys)[:3],s[:,col].mean(),*ci(o[:,col]-s[:,col],ys)[:3],o[:,4+col].mean(),s[:,4+col].mean(),*ci(o[:,4+col]-s[:,4+col],ys)[:3],*ci((o[:,4]-s[:,4])-(o[:,6]-s[:,6]),ys)[:3]];rows.append(row);print(*row[:7],np.round(row[7:],3))
table(A/'cross.csv',rows)

