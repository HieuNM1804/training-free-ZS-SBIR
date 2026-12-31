"""NP vs FP. Change query, selector and gallery independently. One sketch per inference."""
from without_fp31 import *

class NP5(Readouts):
    def both(self,rgb):
        x=self.stem(rgb)
        b=self.L[11]
        wq,wk,_=b.attn.in_proj_weight.chunk(3)
        q=F.linear(b.ln_1(x[0]),wq,b.attn.in_proj_bias[:768]).view(len(rgb),12,1,64)
        z=b.ln_1(x[1:]).transpose(0,1)
        keys=F.linear(z,wk).reshape(len(rgb),49,12,64).transpose(1,2)
        an=((q@keys.transpose(-1,-2)).squeeze(2)/8).softmax(-1)
        af,v=self.read(x)
        reads=[self.message(self.pool(a,v)) for a in (an,af)]
        return t.stack(reads,1),t.stack([an.mean(1),af.mean(1)],1),v

    def photos(self,rgb):
        return self.both(rgb)[0]

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one sketch')
        g,a,v=self.both(rgb[None])
        return t.cat((g[0],self.message(v[0]))),a[0]

def score(vec,att,galleries):
    ids=att.argsort(dim=-1,descending=True,stable=True)[:,:,:5]
    b=t.arange(len(vec),device=vec.device)[:,None,None]
    top=vec[:,2:][b,ids].reshape(len(vec),10,512)
    out={}
    for gallery,G in zip(('NP','FP'),galleries.unbind()):
        s=t.cat([vec[:,:2],top],1)@G
        for i,base in enumerate(('NP','FP')):
            key=base+'_'+gallery
            out[key]=s[:,i]
            for j,route in enumerate(('NP','FP')):
                patch=s[:,2+5*j:7+5*j]
                peak=patch.amax(1)
                out[key+'_max'+route]=(s[:,i]+peak)*.5
                if i==j:
                    out[key+'_mean'+route]=(s[:,i]+patch.mean(1))*.5
                    out['patch'+route+'_'+gallery]=peak
    common=(ids[:,0,:,None]==ids[:,1,None,:]).sum((1,2))
    return out,common
@t.inference_mode()
def main():
    m=NP5(load());log('start',t.cuda.get_device_name())
    for j in '12':
        split='sketchy_'+j;_,g,gl,q,y=paths(split)
        ref=np.load('ensemble49_'+j+'.npz',allow_pickle=False)
        assert np.array_equal(ref['y'],y.numpy())
        G=encode_gallery(m,g,split)
        assert G.shape==(2,512,len(g)) and (G.norm(dim=1)-1).abs().max()<1e-4
        diff=(G[1]-t.from_numpy(np.load('photo'+j+'.npy')).cuda()).abs().max().item()
        log('gallery FP error',diff);assert diff<1e-4
        cut=len(g) if j=='1' else 200; pr=100 if j=='1' else 200
        rank=t.arange(1,cut+1,device='cuda');L=gl.cuda();Y=y.cuda()
        digest=hashlib.sha256();rows=[];overlap=[];n=0
        for vec,att in query_stream(m,q,digest):
            z,common=score(vec,att,G);names=list(z);end=n+len(vec)
            ss=((t.stack(list(z.values()),1)+1)*.5).clamp(t.finfo(t.float32).eps,1.)
            assert t.isfinite(ss).all()
            ix=ss.argsort(dim=-1,descending=True,stable=True)[:,:,:cut]
            hit=L[ix].eq(Y[n:end,None,None]).float();cnt=hit.cumsum(2)
            ap=(hit*cnt/rank).sum(2)*100/cnt[:,:,-1].clamp_min(1)
            rows.append(t.stack([ap,cnt[:,:,pr-1]*(100/pr)],2).cpu());overlap.append(common.cpu());n=end
            if n==32 or n%4096==0:log('queries',j,n)
        v=t.cat(rows).numpy();assert n==len(q) and digest.hexdigest()==str(ref['rgb']) and np.isfinite(v).all()
        checks={'FP_FP':'FP','FP_FP_maxFP':'FP+att5_max','FP_FP_meanFP':'FP+att5'}
        err=[abs(v[:,names.index(a),0]-ref['ap'][:,ref['names'].tolist().index(b)]).mean() for a,b in checks.items()]
        means=v[:,:,0].mean(0,dtype=float);log('means',j,dict(zip(names,means.round(5).tolist())),'err',err)
        assert max(err)<.01 and abs(means[names.index('NP_NP')]-[63.739,62.153][int(j)-1])<.02
        dst=Path('np5_'+j+'.npz');np.savez_compressed(dst,ap=v[:,:,0],pr=v[:,:,1],names=names,y=y.numpy(),overlap=t.cat(overlap).numpy(),rgb=digest.hexdigest())
        log('saved',j,hashlib.sha256(dst.read_bytes()).hexdigest())
    log('DONE np5')
if __name__=='__main__':main()
