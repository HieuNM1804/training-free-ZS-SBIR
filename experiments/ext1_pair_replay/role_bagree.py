"""Label-only AP ceilings on leading-name agreement."""
from .role_bleader import t,np,io,nt,metric,planes,os
from . import role_bleader as lead

def analyze(s,truth,agree):
    order=((s.cpu()+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(s.size(1),1).indices.cuda()
    z=truth.gather(1,order);m=agree.gather(1,order)
    c=z.cumsum(1).double();P=c[:,[-1]];r=t.arange(1,z.size(1)+1,device=z.device,dtype=t.double)
    yes=(z&m).cumsum(1);no=(~z&m).cumsum(1);k=yes[:,[-1]]
    def ap(h):return (h*h.cumsum(1)/r).sum(1)/P[:,0]
    rest=z&~m
    def promote(n):return (n[:,0]+(rest*(c-yes+n)/(r-yes-no+n).clamp_min(1)).sum(1))/P[:,0]
    within=t.where(m,m.cumsum(1)<=k,z)
    neg=((z*c)/(r-no).clamp_min(1)).sum(1)/P[:,0]
    cost=(rest*(r-c-no)/r).sum(1)/P[:,0]
    return t.stack([ap(z),cost,ap(within),neg,promote(k),k[:,0]/P[:,0]],1).cpu()

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']]
    path=io.OUT/('role_'+k.lower()+'leader.npz');a=np.load(path);D={}
    assert a['code']==io.sha(lead.__file__)
    for h in ('BW' if k=='B' else 'N'):
        p,R,pre,Q,G,norm=planes(h,c,c['g'].cuda());w=p.argmax(1);u=R.argmax(1)
        rows=[];first=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=Q[sl]@G.T;hit=(y[sl,None]==lab[None,:]).cuda();m=w[sl,None]==u
            rows.append(analyze(s,hit,m))
            if i%2048==0:
                rank=((s[0].cpu()+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab)).indices
                # Same size sort as the evaluator for these diagnostic examples.
                rank=((s.cpu()+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(lab),1).indices[0]
                first.append(t.stack([hit[0].cpu()[rank],m[0].cpu()[rank]]))
        x=t.cat(rows).numpy();D[h+'A']=x;D[h+'audit']=t.stack(first).numpy()
        error=np.max(np.abs(x[:,0]-a[h+'S'][0,:,0]));print(h,error,x.mean(0),flush=True)
        assert error<1.e-6
        del p,R,pre,Q,G,norm
    np.savez_compressed(io.OUT/('role_'+k.lower()+'agree.npz'),code=io.sha(__file__),ref=io.sha(path),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
