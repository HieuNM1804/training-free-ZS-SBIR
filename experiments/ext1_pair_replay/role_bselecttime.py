from .role_b1trace import io,nt,t,np,wb,pv,normalize,inv
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();B=k=='B'
    h=t.load(io.META/'trace601_q.pt',weights_only=True,mmap=True,map_location='cpu')
    if B:m=pv.rebuild(*c['W'])
    else:D=c['N'][0].cuda()
    def read(j):
        u=t.cat([normalize(v.ln_post(x.cuda())@v.proj,dim=1) for x in h[:,j].split(64)])
        return inv.source(m,u) if B else 100*(u@D.T)
    A=[read(j) for j in (22,23,24)]
    perm=t.as_tensor(np.random.default_rng(42).permutation(len(h)),device='cuda');z=[];idx=[]
    for j in (0,1):
        I=t.cat([x.argsort(dim=1,descending=True,stable=True)[:,:33] for x in A[j].split(128)]);idx.append(I.cpu().numpy().astype('uint16'))
        rows=[]
        for X in A:
            a=X.gather(1,I);b=t.cat([X[w].gather(1,i) for w,i in zip(perm.split(128),I.split(128))]);rows.append(t.stack((a,b)).cpu().float().numpy())
        z.append(rows)
    name='role_'+k.lower()+'selecttime'
    np.savez_compressed(io.OUT/(name+'.npz'),idx=idx,values=z,dev=os.environ['CUDA_VISIBLE_DEVICES'],code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))

if __name__=='__main__':run('B')
