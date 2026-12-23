"""Post hoc order statistics of the two fixed endpoints."""
from . import weight_null as wn,radial
from .radial import io,torch,np,extract

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();y=gl[src].numpy();g=gl.numpy();n=len(g)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    u=wn.radial_axis.references(ij,scale)[0];bank=torch.empty((n,len(scale)),device='cuda')
    orig=np.empty((len(y),n),dtype='i2');x=np.zeros((25,n,3));ap=np.zeros((len(y),3));check=np.zeros((len(y),2))
    for k in [0,1]:
        for l,_,z,photo in extract('photo',ij,scale,'R'):
            assert len(z)==min(n-l,64)
            bank[l:l+len(z)]=wn.project(z,u) if k else z
        for l,_,q,sketch in extract('sketch',ij,scale,'R'):
            score=((wn.project(q,u) if k else q)@bank.T).cpu()
            check[l:l+len(q),k]=wn.metric.evaluate.batched_metrics(score,gl[src[l:l+len(q)]],gl,0,100)[:,0].numpy()
            o=((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy()
            if not k:orig[l:l+len(q)]=o;continue
            for i,b in enumerate(o,l):audit(i,orig[i],b,g,y,x,ap)
            if l%4096==0:print(l,flush=True)
    print('max AP error',np.max(abs(ap[:,:2]-check)))
    np.savez_compressed(io.OUT/'weight_cross_replay.npz',x=x,ap=ap,check=check,y=y,g=g,code=io.sha(__file__),photo=photo,sketch=sketch,wn=io.sha(wn.__file__),base=io.sha(radial.__file__),gpu=torch.cuda.get_device_name())

from .weight_cross import audit
if __name__=='__main__':run()
