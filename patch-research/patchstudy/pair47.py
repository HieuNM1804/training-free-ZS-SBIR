"""Frozen FP readout with a common leave-two-out reference for each pair."""
from without_fp31 import *
import hashlib

class Compare(Readouts):
    def __init__(self,v):
        super().__init__(v)
        self.i,self.j=t.triu_indices(49,49,offset=1,device='cuda')
        grid=t.arange(49,device='cuda')
        self.omit=(grid==self.i[:,None])|(grid==self.j[:,None])
        self.votes=(grid==self.i[:,None]).float()-(grid==self.j[:,None]).float()

    def compare(self,rgb):
        x=self.stem(rgb[None]);z=self.L[11].ln_1(x[1:,0]);v=F.linear(z,self.wv)
        logits=self.bank@z.T
        # Each pair has exactly the same 47 sources for both candidates.
        weights=logits[:,None,:].masked_fill(self.omit[None],-t.inf).softmax(-1)
        context=(weights@v.view(49,12,64).transpose(0,1)).transpose(0,1).reshape(-1,768)
        refs=self.message(context); p=self.message(v)
        fp=self.message(self.pool(logits.softmax(-1)[None],v[None]))
        base=(p*fp).sum(-1); diff=(refs*(p[self.i]-p[self.j])).sum(-1)
        sign=diff.sign(); wins=24.+.5*(sign@self.votes)
        return t.cat([fp,p]),t.cat([base,wins,sign]),refs

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('single sketch')
        return self.compare(rgb)[:2]

    def verify(self,rgb):
        vec,aux,refs=self.compare(rgb)
        a,v=self.read(self.stem(rgb[None]));err=(vec[:1]-self.message(self.pool(a,v))).abs().max()
        for k in [0,57,317,902,1175]:
            keep=~self.omit[k];w=a[0,:,keep];w=w/w.sum(1,keepdim=True)
            sub=(w[:,None,:]@v[0,keep].view(47,12,64).transpose(0,1)).reshape(1,768)
            err=t.maximum(err,(refs[k]-self.message(sub)).abs().max())
        assert err<1e-5
        return float(err)

def stats(raw,L,Y,k):
    s=((raw+1)*.5).clamp(t.finfo(t.float32).eps,1.)
    ix=s.argsort(dim=-1,descending=True,stable=True)[:,:,:k]
    hit=L[ix].eq(Y[:,None,None]).float(); cnt=hit.cumsum(-1)
    rank=t.arange(1,k+1,device=raw.device)
    ap=(hit*cnt/rank).sum(-1)*100/cnt[:,:,-1].clamp_min(1)
    return ap,cnt[:,:,99 if k!=200 else 199]*(1. if k!=200 else .5)

@t.inference_mode()
def main():
    m=Compare(load());log('GPU',t.cuda.get_device_name())
    for j in '12':
        split='sketchy_'+j;_,g,l,q,y=paths(split);k=len(g) if j=='1' else 200
        src=Path('photo'+j+'.npy');assert hashlib.sha256(src.read_bytes()).hexdigest() in Path('gallery_fp.log').read_text()
        G=t.from_numpy(np.load(src)).cuda();Y=y.cuda();L=l.cuda();h=hashlib.sha256()
        raw0=next(iter(data.threaded_batches(Images(q[:3]),3,1,True))).cuda()
        err=max(m.verify(row) for row in raw0);log('check mask',j,err)
        rows=[];meta=[];kd=[];n=0
        for vec,info in query_stream(m,q,h):
            end=n+len(vec);raw=vec@G;ap,pr=stats(raw,L,Y[n:end],k)
            if n%1024==0:
                check=metrics.evaluate_batch(list(zip(raw[0].cpu(),y[n].repeat(50))),l,0 if j=='1' else k,100 if j=='1' else 200)*100
                kd.append((t.stack([ap[0],pr[0]],1).cpu()-check).abs().max().item());log('progress',j,end,kd[-1])
            rows.append(t.stack([ap,pr],2).cpu());meta.append(info.cpu());n=end
        z=t.cat(rows).numpy();x=t.cat(meta).numpy();prev=np.load('phmax_result_'+j+'.npz')
        assert n==len(q) and h.hexdigest()==str(prev['rgb']) and np.array_equal(y.numpy(),prev['y'])
        assert np.isfinite(z).all() and np.isfinite(x).all() and max(kd)<.1
        avg=z[:,1:,0].max(1).mean(dtype=float);fp=z[:,0,0].mean(dtype=float)
        log('reference',j,fp,avg)
        assert abs(avg-prev['base'][:,0,0].mean(dtype=float))<.01 and abs(fp-prev['base'][:,1,0].mean(dtype=float))<.01
        f=Path('pair47_'+j+'.npz')
        np.savez_compressed(f,ap=z[:,:,0],pr=z[:,:,1],cos=x[:,:49],votes=x[:,49:98],sign=x[:,98:].astype('int8'),y=y.numpy(),kd=kd,err=err,rgb=h.hexdigest())
        log('saved',j,hashlib.sha256(f.read_bytes()).hexdigest())
    log('DONE')
if __name__=='__main__':main()
