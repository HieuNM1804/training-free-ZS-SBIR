from without_fp31 import *
class Held(Readouts):
 def one(self,rgb):
  if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch only')
  a,v=self.read(self.stem(rgb[None]));i=a[0].mean(0).argsort(descending=True,stable=True)[:5]
  return t.cat([self.message(self.pool(a,v)),self.message(v[0,i])]),i
 def parts(self,rgb):
  a,v=self.read(self.stem(rgb));u=(a.transpose(1,2)[:,:,:,None]*v.view(len(v),49,12,64)).flatten(2)
  z=(center(F.linear(u,self.W))*self.v.ln_post.weight)@self.v.proj
  return z/z.sum(1).norm(dim=1)[:,None,None]
@t.inference_mode()
def main():
 m=Held(load());log('start',t.cuda.get_device_name())
 for j in '12':
  split='sketchy_'+j;_,g,l,q,y=paths(split);h=hashlib.sha256();parts=[]
  for x in data.threaded_batches(Images(g),128,5,True):
   h.update(memoryview(x.numpy()).cast('B'));parts.append(m.parts(x.cuda()))
  assert h.hexdigest()==C['coverage'][split][2]
  G=t.from_numpy(np.load('photo'+j+'.npy')).cuda();V=t.cat(parts);parts.clear()
  err=(V.sum(1)-G.T).abs().max().item();log('gallery',j,err);assert err<1e-4
  V=V.flatten(0,1).T.contiguous();L=l.cuda();ids=np.sort(np.random.default_rng(42).choice(len(q),1536,replace=False));Y=y[ids].cuda()
  k=len(g) if j=='1' else 200;rank=t.arange(1,k+1,device='cuda');out=[];n=0
  for u,i in query_stream(m,[q[a] for a in ids],hashlib.sha256()):
   f=(u@G);z=(u[:,1:]@V).view(len(u),5,len(g),49);d=z.sum(-1);peak=d.amax(1)
   win=(d[:,:,:,None]-z).argmax(1,keepdim=True);cross=z.gather(1,win).sum(-1).squeeze(1)
   assert (peak-cross).min()>-1e-5 and (d-f[:,1:]).abs().max()<1e-4
   s=t.stack([f[:,0],(f[:,0]+peak)/2,(f[:,0]+cross)/2],1)
   ix=s.argsort(dim=2,descending=True,stable=True)[:,:,:k];hit=L[ix].eq(Y[n:n+len(u),None,None]).float();cnt=hit.cumsum(2)
   ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
   gap=(peak-cross).gather(1,ix[:,1]);r=hit[:,1].diff(dim=1);b=-gap.diff(dim=1)*r
   out.append(t.cat([ap,t.stack([(b>1e-6).sum(1),(b< -1e-6).sum(1),r.abs().sum(1)],1)],1).cpu());n+=len(u)
  a=t.cat(out).numpy();assert n==1536 and np.isfinite(a).all()
  np.savez('held49pilot_'+j+'.npz',a=a,y=Y.cpu().numpy(),ids=ids);log('done',j,a.mean(0,dtype=float),hashlib.sha256(Path('held49pilot_'+j+'.npz').read_bytes()).hexdigest())
  del V,z,G
main()
