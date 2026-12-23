"""Numerically compare the label-free API against the original Ext-1 experiment."""
from . import refine_descriptor as rd, native_ties as nt, refine_measure as rm
from .radial import io,torch,np

@torch.inference_mode()
def run():
    io.setup()
    _,c=nt.cached()
    T,mu=rm.bank(c)
    model=rd.ReferenceMeasure(c['W'].cuda(),c['N'].cuda())
    torch.testing.assert_close(T,model.text,rtol=0,atol=0)
    torch.testing.assert_close(mu,model.mass,rtol=0,atol=0)
    errors=[]
    for j,(name,key) in enumerate([('sketch','q'),('photo','g')]):
        X=c[key].cuda()
        full=0.;single=0.
        for batch in X.split(512):
            a=model.descriptor(batch,name)
            b=rm.embed(batch,T[j],mu,False)
            full=max(full,float((a-b).abs().max()))
            z=model.descriptor(batch[0],name)
            single=max(single,float((a[0]-z).abs().max()))
            torch.testing.assert_close(z,a[0],atol=1.e-5,rtol=1.e-4)
        assert full==0.
        print(name,len(X),full,single,flush=True)
        errors.append([len(X),full,single])
    np.savez_compressed(io.OUT/'refine_replay.npz',errors=np.array(errors),ref=io.sha(io.OUT/'native_support.npz'),
        code=io.sha(__file__),api=io.sha(rd.__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
