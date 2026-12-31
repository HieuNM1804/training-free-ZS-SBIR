from boundary import *
@t.inference_mode()
def main():
 m=Boundary(load());log(m.names,t.cuda.get_device_name())
 for j in '12':
  split='sketchy_'+j;_,g,gl,q,y=paths(split);ref=np.load('../ab_'+j+'.npz');assert np.array_equal(y.numpy(),ref['labels'])
  G=m.index(split);assert G.shape==(len(m.names),512,len(g)) and (G.norm(dim=1)-1).abs().max()<1e-4
  A,B=Images(q)[0].cuda(),Images(q)[-1].cuda();a=retrieve_one(A,G,m);retrieve_one(B,G,m);assert t.equal(a,retrieve_one(A,G,m))
  ix=t.randperm(len(g),device='cuda');
  for ids in (ix,ix[:513],t.cat([ix,ix[:13]])):assert (a[:,ids]-retrieve_one(A,G[:,:,ids],m)).abs().max()<1.e-5
  h=hashlib.sha256();rows=[];extra=[];kd=[];n=0;L=gl.cuda();Y=y.cuda();cut=len(g) if j=='1' else 200;pr=100 if j=='1' else 200;rank=t.arange(1,cut+1,device='cuda')
  for vec,info in query_stream(m,q,h):
   raw=t.bmm(vec.transpose(0,1),G).transpose(0,1);s=((raw+1)*.5).clamp(min=t.finfo(t.float32).eps,max=1.)
   order=s.argsort(dim=2,descending=True,stable=True) if j=='1' else s.topk(cut,dim=2).indices
   hit=L[order].eq(Y[n:n+len(vec),None,None]).float();cum=hit.cumsum(2);ap=(hit*cum/rank).sum(2)*100/cum[:,:,-1].clamp_min(1)
   rows.append(t.stack([ap,cum[:,:,pr-1]*(100/pr),vec.norm(dim=2)],-1).cpu());extra.append(info.cpu())
   pairs=zip(raw[:,4].cpu(),y[n:n+len(vec)],strict=True);kd.append(t.cat(list(metrics.metric_batches(pairs,gl,0 if j=='1' else 200,pr,1)))*100)
   n+=len(vec)
   if n%2048==0 or n==32:log(j,n)
  v=t.cat(rows).numpy();k=t.cat(kd).numpy();err=abs(v[:,:2,0]-ref['kd'][:,[1,5]]).mean(0)
  assert n==len(q) and np.isfinite(v).all() and err.max()<.01 and abs(v[:,:,2]-1).max()<.001 and h.hexdigest()==str(ref['rgb']),err
  assert abs(k[:,0]-v[:,4,0]).mean()<.01
  v[:,4,:2]=k;dest=Path('boundary_'+j+'.npz');np.savez_compressed(dest,ap=v[:,:,0],pr=v[:,:,1],extra=t.cat(extra).numpy(),y=y.numpy(),names=m.names,err=err,rgb=h.hexdigest())
  log(dest,hashlib.sha256(dest.read_bytes()).hexdigest(),v[:,:,0].mean(0,dtype=float).round(4),err)
 log('DONE')
main()


