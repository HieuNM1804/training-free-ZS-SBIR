from .radial import io,torch,np
@torch.inference_mode()
def run():
    io.setup();_,g,s=io.labels();out={}
    for name,files in zip(('sketch','photo'),io.paths()):
        acc=[]
        for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True):
            v=b.cuda().double().mean(-1)
            u=torch.nn.functional.pad(v[:,None],(1,1,1,1),mode='replicate')[:,0]
            x=u[:,1:-1,2:]-u[:,1:-1,:-2];y=u[:,2:,1:-1]-u[:,:-2,1:-1]
            m=torch.sqrt(x*x+y*y);z=torch.stack([m,(x*x-y*y)/m.clamp_min(1.e-15),2*x*y/m.clamp_min(1.e-15)],1)
            u=z.reshape(len(b),3,7,32,7,32).sum((3,5)).flatten(2)
            acc.append(u.cpu().numpy())
        q=np.concatenate(acc);print(name,q.shape,flush=True)
        out[name]=q
    np.savez_compressed(io.OUT/'shape_trace.npz',**out,g=g.numpy(),s=s.numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
