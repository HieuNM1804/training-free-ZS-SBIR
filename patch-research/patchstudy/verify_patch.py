from reference import Reference,Images,paths,load,log,Path,np,t
from patch_readout import encode,retrieve_one
@t.inference_mode()
def main():
 v=load().eval();m=Reference(v);log('device',t.cuda.get_device_name());results=[]
 for j in '12':
  _,g,gl,q,y=paths('sketchy_'+j);gi=Images(g);qi=Images(q)
  idx=t.from_numpy(np.load('depth'+j+'.npy')[[0,2]]).cuda()
  errs=[]
  for k in np.linspace(0,len(g)-1,8,dtype=int):
   im=gi[int(k)].cuda()
   for l,d in enumerate(['post','mid']):
    p=encode(v,im,sketch=False,depth=d);errs.append((p-idx[l,:,k]).abs().max())
  for k in np.linspace(0,len(q)-1,16,dtype=int):
   im=qi[int(k)].cuda();ref=m.one(im)[0]
   for l,d in [(3,'post'),(9,'mid')]:
    after=encode(v,im,sketch=True,depth=d);errs.append((after-ref[l]).abs().max())
    s=retrieve_one(v,im,idx[1].T,depth=d);errs.append((s-ref[l]@idx[1]).abs().max())
   errs.append((encode(v,im,sketch=True,depth='post',subtract=False)-ref[0]).abs().max())
  try:retrieve_one(v,t.stack([im,im]),idx[1].T)
  except ValueError:pass
  else:raise RuntimeError('invalid batch was accepted')
  error=t.stack(errs).max().item();log(j,len(q),len(g),'max_abs',error);assert error<1.e-5
 log('VERIFIED')
main()
