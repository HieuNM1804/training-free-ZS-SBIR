"""P207. Matched readouts from one frozen pass."""
import torch as t
import torch.nn.functional as F
def center(x):return x-x.mean(-1,keepdim=True)

@t.inference_mode()
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for i in range(9):
        seq=blocks[i](seq)
        if i==8: e9=seq
    b10=blocks[9]
    x10=e9+b10.attention(b10.ln_1(e9))
    seq=x10+b10.mlp(b10.ln_2(x10))
    b=blocks[10]
    a=b.attention(b.ln_1(seq))
    prev=seq+a
    update=b.mlp(b.ln_2(prev))
    u=prev+update
    b=blocks[11]
    norm=b.ln_1(u)
    first=u+b.attention(norm)
    native=first+b.mlp(b.ln_2(first))
    def read(x):
        return F.normalize(v.ln_post(x)@v.proj,dim=-1)
    def final(x):
        return read(x+b.mlp(b.ln_2(x)))
    x=u[1:].transpose(0,1)
    z=norm[1:].transpose(0,1)
    att=b.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,_,bv=att.in_proj_bias.chunk(3)
    W=att.out_proj.weight
    n=len(z)
    init=v.ln_pre(v.class_embedding+v.positional_embedding[0])
    q0=F.linear(b.ln_1(init),wq,bq).reshape(12,64)
    bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
    def route(x):
        return F.linear(x,bank).transpose(1,2)
    def values(x):
        return F.linear(x,wv).reshape(n,49,12,64).transpose(1,2)
    def pool(logit,table):
        return (logit.softmax(-1).unsqueeze(-2)@table).squeeze(-2).flatten(-2)
    def message(x):
        return F.normalize((center(F.linear(x,W))*v.ln_post.weight)@v.proj,dim=-1)
    def ar(x):
        return final(u[0]+F.linear(x+bv,W,att.out_proj.bias))
    q=F.linear(norm[0],wq,bq).reshape(n,12,64)
    key=F.linear(z,wk).reshape(n,49,12,64).transpose(1,2)
    natural=(q.unsqueeze(-2)@key.transpose(-1,-2)).squeeze(-2)/8
    base=route(z)
    table=values(z)
    original=pool(natural,table)
    fp=pool(base,table)
    def linear(y):
        return (center(y)*v.ln_post.weight)@v.proj
    patch=F.linear(fp,W)
    full=F.linear(fp+bv,W,att.out_proj.bias)
    c=u[0]
    m1=b.mlp(b.ln_2(c+full))
    m0=b.mlp(b.ln_2(full))
    return read(native[0]),t.stack([read(c+full+m1),read(full+m0),read(full+m1),read(c+full+m0)],1)

def semantic(features,bank,gallery=False):
    n=len(bank);pad=(-n)%128
    aligned=F.pad(bank,(0,0,0,pad))
    def prob(v):
        x=(100*(v@aligned.T))[...,:n]
        return F.pad(x,(0,pad),value=-t.inf).softmax(-1)
    def root(v):return F.normalize(prob(v).sqrt(),dim=-1)
    base,fp1,routed,route0,clip,clip0=features
    readings=[root(base)]
    if gallery: readings.extend((root(routed),root(route0)))
    else: readings.extend((F.normalize(prob(base),dim=-1),root(fp1)))
    return t.stack(readings+[root(clip),root(clip0)],1)

def rotate(x):
    return t.stack((-x[:,1::2],x[:,::2]),-1).flatten(1)

def isolate(f,r):
    unit=lambda x:F.normalize(x,dim=-1)
    dot=lambda x,y:(x*y).sum(-1,keepdim=True)
    x=unit(r)
    perp=f-dot(f,x)*x
    p=t.where(perp.norm(dim=-1,keepdim=True)>1e-6,unit(perp),f)
    j=rotate(x)
    y=j-dot(f,j)*f
    alt=t.where(y.norm(dim=-1,keepdim=True)>1e-6,unit(y),rotate(f))
    c=dot(p,f)
    return p,unit(c*f+(p-c*f).norm(dim=-1,keepdim=True)*alt)


def compare(photos,q):
    a,b=photos
    x,y=q
    # All 20 rows are independent experiments. Always one unit-vector dot product.
    def text(i,j):return t.cat([(z*y[i]).sum(-1) for z in b[j].split(2048)])
    def image(i,j):return (a[:,j]*x[i]).sum(-1)
    rows=[image(i,j) for i,j in [(0,0),(1,1),(2,1),(1,3),(1,4)]]
    specs=[(1, 0, 0), (1, 1, 0), (0, 1, 5), (1, 0, 1), (1, 2, 1), (1, 0, 2), (1, 2, 2), (0, 6, 0), (0, 0, 6), (0, 6, 6), (1, 3, 3), (1, 4, 3), (1, 3, 4), (1, 4, 4), (0, 1, 7)]
    return t.stack(rows+[(text if sem else image)(i,j) for sem,i,j in specs])

def permutations():
    g=t.Generator().manual_seed(42)
    return t.stack([t.randperm(49,generator=g) for _ in range(12)])

@t.inference_mode()
def banks(w):
    from .visual import Transformer,LayerNorm
    import numpy as np,base64,hashlib
    import zlib
    ids=np.frombuffer(zlib.decompress(base64.b64decode(IDBITS)),dtype='<u2').reshape(601,19)
    assert hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
    mask=t.full((77,77),float('-inf')).triu_(1)
    enc=Transformer(512,12,8,mask)
    enc.load_state_dict({k[12:]:x for k,x in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512);ln.load_state_dict({k[9:]:x for k,x in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False);ln=ln.cuda().eval().requires_grad_(False)
    tok,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]
    def run(x):
        n=x.shape[1]
        for b in enc.resblocks:b.attn_mask=mask[:n,:n].to(x.device)
        e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1)
        return F.normalize(ln(e)[t.arange(len(x),device=x.device),x.argmax(-1)]@proj,dim=-1)
    result=[];errs=[]
    for prefix in [[49406,320,3610,539,320],[49406,320,1125,539,518]]:
        tokens=t.zeros((len(ids),24),dtype=t.long,device='cuda')
        tokens[:,:5]=t.tensor(prefix);tokens[:,5:]=t.from_numpy(ids.astype('i8'))
        out=t.cat([run(x) for x in tokens.split(128)])
        err=(run(F.pad(tokens[:128],(0,53)))-out[:128]).abs().max().item()
        assert err<1.e-5 and t.isfinite(out).all(),err
        result.append(out);errs.append(err)
    return result,errs

IDSHA='1338a545480b16b76791bfdf94bd6cc667694ab29c44fbc20d6516305aff72aa'
IDBITS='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'