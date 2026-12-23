from .role_b1inverse import io,t,np,nt,pv,source
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();q=c['q'].cuda();B=k=='B'
    D,T=c['W' if B else 'N'].cuda()
    X=100*(q@D.T);Y=100*(q@T.T)
    L=source(pv.rebuild(*c['W']),q) if B else X
    I=t.cat([h.argsort(dim=1,descending=True,stable=True)[:,:33] for h in L.split(128)])
    perm=np.random.default_rng(42).permutation(len(q));a,b=X.gather(1,I),Y.gather(1,I)
    null=t.cat([(Y[v]-X[v]).gather(1,u) for u,v in zip(I.split(128),t.as_tensor(perm,device=q.device).split(128))])
    name='role_'+k.lower()+'weaktxt'
    np.savez_compressed(io.OUT/(name+'.npz'),idx=I.short().cpu().numpy().view('uint16'),
        values=t.stack((b,b-a,null),0).cpu().numpy(),dev=os.environ['CUDA_VISIBLE_DEVICES'],
        code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],gpu=t.cuda.get_device_name(),
        caller=io.sha(Path(__file__).with_name(name+'.py')))
    print(name,I.shape)

if __name__=='__main__':run('B')
