from without_fp31 import *
@t.inference_mode()
def main():
 m=Readouts(load());log('device',t.cuda.get_device_name())
 for j in ('1','2'):
  split='sketchy_'+j;dest=Path('ab_'+j+'.npz')
  if dest.exists(): continue
  _,g,gl,q,y=paths(split);G=encode_gallery(m,g,split);h=hashlib.sha256()
  a,k=evaluate(query_stream(m,q,h),G,split,y,gl)
  assert a.shape==(len(q),2,8) and k.shape==(len(q),6) and np.isfinite(a).all() and np.isfinite(k).all()
  mae=np.abs(a[:,[0,1,0,1,0,1],[0,1,2,2,5,5]]-k).mean(0)
  log('MAE',mae,'sha',h.hexdigest());log('results',a.mean(0),k.mean(0));assert mae.max()<.01
  np.savez_compressed(dest,ap=a,kd=k,labels=y.numpy(),mae=mae,rgb=h.hexdigest())
  log('saved',dest)
 log('FINISHED')
main()
