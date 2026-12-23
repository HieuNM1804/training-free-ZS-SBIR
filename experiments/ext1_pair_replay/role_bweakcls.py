from .role_b1trace import io,nt,t,np,wb,pv,normalize,inv,extract
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    reader=wb.setup();r,c=nt.cached();v=reader.visual;B=k=='B'
    states=extract(reader,io.paths()[0],c['q'])
    if B:
        path=io.META/'trace601_q.pt'
        if not path.exists(): t.save(states,path)
        else: assert t.equal(states,t.load(path,weights_only=True,mmap=True))
        model=pv.rebuild(*c['W'])
    else:D=c['N'][0].cuda()
    def logits(j):
        u=t.cat([normalize(v.ln_post(x.cuda())@v.proj,dim=1) for x in states[:,j].split(64)])
        return inv.source(model,u) if B else 100*(u@D.T)
    L=logits(24);I=t.cat([x.argsort(dim=1,descending=True,stable=True)[:,:33] for x in L.split(128)])
    perm=t.as_tensor(np.random.default_rng(42).permutation(len(L)),device='cuda');out=[]
    for j in (22,23,24):
        Z=logits(j) if j!=24 else L
        a=Z.gather(1,I);b=t.cat([Z[z].gather(1,i) for z,i in zip(perm.split(128),I.split(128))]);out.append(t.stack([a,b]).cpu().numpy())
    name='role_'+k.lower()+'weakcls'
    np.savez_compressed(io.OUT/(name+'.npz'),idx=I.cpu().numpy().astype('uint16'),values=np.array(out),dev=os.environ['CUDA_VISIBLE_DEVICES'],code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))

if __name__=='__main__':run('B')
