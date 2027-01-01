"""Exactly remove one last-block CLS-to-patch edge, retaining other keys."""
from without_fp31 import *

class Edge(Readouts):
    def __init__(self,vision):
        super().__init__(vision)
        self.mask=t.eye(49,device='cuda',dtype=t.bool)

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:
            raise ValueError('one RGB sketch required')
        h=self.stem(rgb[None])[:,0]
        block=self.L[-1]; att=block.attn
        norm=block.ln_1(h)
        wq,wk,wv=att.in_proj_weight.chunk(3)
        bq,_,bv=att.in_proj_bias.chunk(3)
        q=F.linear(norm[0],wq,bq).view(12,1,64)
        k=F.linear(norm[1:],wk).view(49,12,64).transpose(0,1)
        v=F.linear(norm[1:],wv).view(49,12,64).transpose(0,1)
        logits=(q@k.mT)/8
        masks=logits.expand(-1,49,-1).masked_fill(self.mask[None],-t.inf)
        weights=t.cat([logits,masks],1).softmax(-1)
        mixed=(weights@v).transpose(0,1).reshape(50,768)+bv
        first=h[0]+att.out_proj(mixed)
        last=first+block.mlp(block.ln_2(first))
        feature=F.normalize(self.v.ln_post(last)@self.v.proj,dim=-1)
        return feature,weights[:,0].mean(0)

    def literal(self,rgb,pos):
        # Re-run PyTorch multihead attention with the key actually removed.
        h=self.stem(rgb[None])
        block=self.L[-1];z=block.ln_1(h)
        left=z[1:]
        if pos>=0:left=t.cat([left[:pos],left[pos+1:]],0)
        a=block.attn(z[:1],left,left,need_weights=True)[0]
        first=h[:1]+a
        out=first+block.mlp(block.ln_2(first))
        return F.normalize(self.v.ln_post(out)@self.v.proj,dim=-1)[0,0]

@t.inference_mode()
def run():
    model=Edge(load())
    for j in '12':
        _,_,_,q,_=paths('sketchy_'+j)
        z=np.load('p376_ce'+j+'.npz')
        base=z['q']
        err=0.;e0=0.;n=0
        for ix in [0,len(q)//2,len(q)-1]:
            rgb=Images(q)[ix].cuda()
            y,_=model.one(rgb)
            for p in [-1,0,18,24,48]:
                err=max(err,float((y[p+1]-model.literal(rgb,p)).abs().max()))
        log('literal',j,err)
        assert err<2e-4
        sha=hashlib.sha256()
        path=Path(f'ce_retract{j}.npy')
        assert not path.exists()
        d=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(q),49,512))
        for y,w in query_stream(model,q,sha):
            end=n+len(y);a=y.cpu().numpy()
            e0=max(e0,float(abs(a[:,0]-base[n:end]).max()))
            assert np.isfinite(a).all() and e0<2e-4
            d[n:end]=a[:,1:]
            n=end
            if n%4096==0:log('cached',j,n,e0)
        d.flush();del d
        assert n==len(q) and sha.hexdigest()==str(z['rgb'])
        with path.open('rb') as f:hh=hashlib.file_digest(f,'sha256').hexdigest()
        out=dict(sketches=n,rgb=sha.hexdigest(),sha=hh,max_base_err=e0,literal_err=err)
        export=Path(f'ce_retract_{j}.json');export.write_text(json.dumps(out))
        print(j,hh,export,hashlib.sha256(export.read_bytes()).hexdigest(),flush=True)
    print('DONE')

if __name__=='__main__':run()
