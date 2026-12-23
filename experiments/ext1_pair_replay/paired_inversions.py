"""Post hoc matched errors. No score fusion or change to the three rankings."""
from pathlib import Path
from types import SimpleNamespace
from . import radial
from .radial import io,torch,np,extract,normalize,freeze
from torch.nn import functional as F
@torch.inference_mode()
def rebuild(sketch,photo,device="cuda"):
    # Match baseline/clip-text601-k8-sum, baselines/text601_k8_sum/geometry.py.
    # The beta-30 query consumes the text geometry only. Transport is never used.
    x,y = sketch.double().cpu(),photo.double().cpu()
    assert x.shape==y.shape==(601,512)
    def top(a,n):
        return torch.linalg.svd(a,full_matrices=False).Vh[:n].T.contiguous()
    def exclude(a,q):
        return F.normalize(a-(a@q)@q.T,dim=1)
    def geometry(a,power):
        _,s,v = torch.linalg.svd(a,full_matrices=False)
        spec = s.square()/len(a)
        return v.T.contiguous(),(spec+.1*spec.max()).pow(power)
    domain = top(x-y,4)
    x = exclude(x,domain)
    common = top(x,1)
    x = exclude(x,common)
    inp,alpha = geometry(x,-.125)
    atoms = F.normalize((x@inp)*alpha,dim=1)
    target = exclude(y,top(y,2))
    out,beta = geometry(target,-.5)
    fields = dict(domain=domain,common=common,input_basis=inp,input_scale=alpha,
                  atoms=atoms,target=target,output_basis=out,output_scale=beta)
    b = SimpleNamespace(**{k:v.to(device) for k,v in fields.items()})
    b.output_atoms = ((b.target@b.output_basis)*b.output_scale)@b.output_basis.T
    return b


@torch.inference_mode()
def query(model,sketches,k,beta):
    result=[]
    for batch in sketches.split(128):
        q=normalize(batch.double(),dim=-1)
        q=normalize(q-(q@model.domain)@model.domain.T,dim=-1)
        semantic=normalize(q-(q@model.common)@model.common.T,dim=-1)
        q=normalize((semantic@model.input_basis)*model.input_scale,dim=-1)
        values,ids=(q@model.atoms.T).topk(k,dim=-1)
        weights=(beta*values).softmax(dim=-1)
        text=(model.target[ids]*weights[:,:,None]).sum(1)
        text=normalize(((text@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1)
        result.append(normalize(text,dim=-1).float())
    return torch.cat(result)

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;bank=io.fixed.filters(reader)
    mu,sd=[torch.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    desc=[];err=0.
    for role,paths in zip(('sketch','photo'),io.paths()):
        fixed=freeze.source(role)[0]['visual'].cuda();rows=[]
        for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:z=layer(z)
            err=max(err,float((io.fixed.read(reader,z[1:],bank)-fixed[64*j:64*(j+1)]).abs().max()))
            rows.append(normalize(v.ln_post(reader.blocks[-1](z)[0])@v.proj))
            if j%128==0:print(role,j,err,flush=True)
        desc.append((torch.cat(rows),fixed))
    import json
    from baselines.text601_k8_sum import native_clip
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json'
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    raw=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    ids=torch.zeros(1202,77,dtype=torch.long,device='cuda')
    for i,words in enumerate(json.loads(tok.read_bytes())['ids']):
        for j,row in enumerate(words):ids[601*i+j,:len(row)]=torch.tensor(row,device='cuda')
    T=normalize(torch.cat([raw.encode_text(b) for b in ids.split(128)])).view(2,601,512)
    Q,G=[(100*(u[0]@text.T)).softmax(1) for u,text in zip(desc,T)]
    base=query(rebuild(*T),desc[0][0],601,30.);gallery=desc[1][0]
    _,gl,src=io.labels();y=gl[src];N=len(y);n=len(gl)
    ranks=np.empty((3,N,n),dtype='i2');tie=np.empty_like(ranks);ap=np.zeros((N,3))
    def record(l,s,h):
        sl=slice(l,l+len(s));z=((s.cpu()+1.)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.)
        val,o=z.topk(n,dim=1,sorted=True);j=torch.arange(1,n+1).expand_as(o)
        eq=torch.cat([torch.zeros(len(s),1,dtype=torch.bool),val[:,1:]==val[:,:-1]],1)
        group=torch.where(eq,0,j).cummax(1).values
        ranks[h,sl]=torch.empty_like(o).scatter_(1,o,j).short().numpy()
        tie[h,sl]=torch.empty_like(o).scatter_(1,o,group).short().numpy()
        hit=gl[o]==y[sl,None];ap[sl,h]=((hit.cumsum(1)/j.double())*hit).sum(1).numpy()/hit.sum(1).numpy()
    for l in range(0,N,64):
        record(l,base[l:l+64]@gallery.T,1);record(l,Q[l:l+64]@G.T,2)
    print('text AP',ap.mean(0),err,flush=True);assert err<1e-5
    del reader,v,desc,raw,base,gallery,Q,G,fixed

    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    R=torch.empty((n,len(scale)),device='cuda')
    for l,_,z,photo in extract('photo',ij,scale,'R'):R[l:l+len(z)]=z
    for l,_,z,sketch in extract('sketch',ij,scale,'R'):record(l,z@R.T,0)
    print('AP',ap.mean(0),flush=True)
    g,s,y=gl.numpy(),src.numpy(),y.numpy();u=contrast(ranks,tie,g,s,y,ap)
    np.savez_compressed(io.OUT/'paired_inversions.npz',x=u,ap=ap,g=g,s=s,y=y,err=err,code=io.sha(__file__),photo=photo,sketch=sketch,base=io.sha(radial.__file__),tokens=io.sha(tok),gpu=torch.cuda.get_device_name())

def contrast(r,t,g,s,y,ap):
    x=np.zeros((2,len(s),6,5),dtype='f');rngs=[np.random.default_rng(k) for k in (42,43)]
    ids=np.argsort(g,kind='stable');back=ids.argsort();n=np.bincount(g);k=2048
    def replace(v):
        a=n[g[v]];off=(n.cumsum()-n)[g[v]]
        return ids[off+(back[v]-off+rng.integers(1,a))%a]
    for i,c in enumerate(y):
        o=np.argsort(r[0,i]);pos=o[g[o]==c];neg=o[g[o]!=c];rp=r[0,i,pos].astype(float)
        m=rp.astype(int)-np.arange(1,len(pos)+1);cost=m/(len(pos)*rp);loss=cost.sum()
        assert abs(1-ap[i,0]-loss)<1e-10
        if loss==0:continue
        same=np.where((s==s[i])&(np.arange(len(y))!=i))[0];other=np.where((y==c)&(s!=s[i]))[0]
        for j,rng in enumerate(rngs):
            b=rng.choice(len(pos),k,p=cost/loss);p=pos[b];a=neg[rng.integers(m[b])];P,A=replace(p),replace(a)
            assert (P!=p).all() and (A!=a).all() and (g[P]==c).all() and (g[A]==g[a]).all() and (r[0,i,p]>r[0,i,a]).all()

            redraw=rng.choice(same,k) if len(same) else None
            cases=[(i,p,a),(redraw,p,a),(rng.choice(other,k),p,a),(i,P,a),(i,p,A),(i,P,A)]
            for h,(idx,plus,minus) in enumerate(cases):
                if idx is None:continue
                e=r[1:,idx,minus]<r[1:,idx,plus];both=e[0]&e[1]
                strict=(t[1:,idx,minus]<t[1:,idx,plus]).all(0)
                tied=(t[1:,idx,minus]==t[1:,idx,plus]).any(0)
                assert not (strict&~both).any()
                x[j,i,h]=np.mean(np.stack([e[0],e[1],both,strict,tied]),1)
        if i%4096==0:print('matched',i,flush=True)
    return x

if __name__=='__main__':run()
