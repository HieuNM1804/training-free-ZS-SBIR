"""P217. Matched readouts from one frozen pass."""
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
    dn=F.linear(original+bv,W,att.out_proj.bias)
    df=F.linear(fp+bv,W,att.out_proj.bias)
    raw=linear(u[0])
    # Keep the integer batch size used by values().
    unit=lambda x:F.normalize(x,dim=-1)
    base=message(fp)
    proj,sham=isolate(base,raw)
    layer=blocks[10]
    def f(y):
        zz=b.ln_1(y)[1:].transpose(0,1)
        return message(pool(route(zz),values(zz)))
    plain=layer.mlp(layer.ln_2(seq))
    off=f(seq+plain)
    context=f(seq+update)
    shuffled=t.cat([prev[:1],seq[1:]+a[1:][perm]],0)
    placebo=f(seq+layer.mlp(layer.ln_2(shuffled)))
    routed=ar(fp)
    vis=t.stack([read(native[0]),base,proj,context,placebo,routed],1)
    u_cls=u[0]
    h=F.linear(fp,W)
    u=F.layer_norm(h,(h.shape[-1],),v.ln_post.weight,None,v.ln_post.eps)@v.proj
    full=v.ln_post(h)@v.proj
    den=lambda a:a.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    ratio=den(u)/den(full)
    pre=u_cls+df
    route0=unit(linear(pre+b.mlp(b.ln_2(pre))))
    return vis,(base,unit(full),ratio*base,full/den(u),routed,route0)

def transplant(order,shape):
    idx=t.argsort(order,dim=-1,stable=True)
    return t.empty_like(order).scatter_(-1,idx,shape.sort(-1).values)

def ranks(x):
    # Zero-based ranks. Equal logits follow increasing frozen vocabulary ID.
    ix=t.argsort(x,dim=-1,descending=True,stable=True)
    j=t.arange(x.size(-1),device=x.device).expand_as(ix)
    return t.empty_like(ix).scatter_(1,ix,j)

def union_size(a,b):
    # Count rivals preceding a token in BOTH lists via stable radix partition.
    # Each prefix block is in b order. Each pair is counted at its first differing bit of a.
    n=a.size(1);i=t.arange(n,device=a.device).expand_as(a)
    v=t.empty_like(a).scatter_(1,b,a);count=t.zeros_like(a)
    for bit in reversed(range((n-1).bit_length())):
        half=1<<bit;start=(i>>(bit+1))<<(bit+1)
        right=(v>>bit)&1
        prefix=F.pad((1-right).cumsum(1),(1,0))
        left=prefix[:,:-1]-prefix.gather(1,start)
        dest=t.where(right.bool(),half+i-left,start+left)
        count=t.empty_like(count).scatter_(1,dest,count+right*left)
        v=t.empty_like(v).scatter_(1,dest,v)
    return a+b-count.gather(1,a)

def winners(m):
    # Integral of p*(1-p)^m on [0,1]. Condition on the event of a shared winner.
    # Pad each row before reduction so alignment cannot depend on photo order.
    # Zero padding preserves the norm. Round once after normalizing in float64.
    r=m.double()+1
    v=F.pad((r*(r+1)).rsqrt(),(0,(-m.size(-1))%128))
    return F.normalize(v,dim=-1)[...,:m.size(-1)].float().contiguous()

def orthogonal(bank):
    # Same signed coordinate permutation for sketch and photo banks.
    g=t.Generator().manual_seed(42)
    i=t.randperm(bank.size(1),generator=g)
    sign=2*t.randint(2,(len(i),),generator=g)-1
    return bank.index_select(1,i.to(bank.device))*sign.to(bank)

def cone(m):
    # Stable difference of consecutive square roots, at one-based ranks.
    r=m.double()+1
    x=(r.sqrt()+(r-1).sqrt()).reciprocal()
    norm=F.pad(x,(0,(-m.size(-1))%128)).norm(dim=-1,keepdim=True)
    return (x/norm).float().contiguous()

def semantic(features,bank,gallery=False):
    n=len(bank);pad=(-n)%128
    aligned=F.pad(bank,(0,0,0,pad))
    def logits(v):return (100*(v@aligned.T))[...,:n]
    def prob(x):return F.pad(x,(0,pad),value=-t.inf).softmax(-1)
    def root(x):return F.normalize(prob(x).sqrt(),dim=-1)
    def centered(v):
        z=v.double()
        x=F.pad(z[:,:n]-z.sum(dim=-1,keepdim=True)/n,(0,pad))
        return F.normalize(x,dim=-1).float()
    a=logits(features[0]);ref=root(a)
    if gallery:
        b=logits(features[4]);ra,rb=ranks(a),ranks(b)
        profile=transplant(b,winners(union_size(ra,rb)))
        return t.stack([ref,root(b),*[F.pad(x,(0,pad)) for x in
                 (profile,winners(rb),cone(rb))]],1)
    null=(100*(features[0]@orthogonal(aligned).T))[...,:n]
    alt=root(transplant(a,null))
    return t.stack([ref,F.normalize(prob(a),dim=-1),alt,centered(ref),centered(alt)],1)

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
    rows.extend([text(0,0),text(1,0),image(1,5)])
    return t.stack(rows+[text(i,j) for i,j in [(0, 1), (0, 2), (0, 3), (0, 4), (2, 1), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (4, 4)]])

def permutations():
    g=t.Generator().manual_seed(42)
    return t.stack([t.randperm(49,generator=g) for _ in range(12)])

@t.inference_mode()
def banks(w):
    from .visual import Transformer,LayerNorm
    import numpy as np,base64,hashlib
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
    assert len(ids)==32875 and hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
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
        return F.normalize(ln(e)[:,7]@proj,dim=-1)
    result=[];errs=[]
    for prefix in [[49406,320,3610,539,320],[49406,320,1125,539,518]]:
        tokens=t.zeros((len(ids),8),dtype=t.long,device='cuda')
        tokens[:,:5]=t.tensor(prefix);tokens[:,5]=t.from_numpy(ids);tokens[:,6:]=t.tensor([269,49407])
        out=t.cat([run(x) for x in tokens.split(128)])
        err=(run(F.pad(tokens[:128],(0,69)))-out[:128]).abs().max().item()
        assert err<1.e-5 and t.isfinite(out).all(),err
        result.append(out);errs.append(err)
    return result,errs

# Native CLIP word IDs from the archived single-vocabulary control, bit packed.
IDSHA='22e4f24767b88e589f5a73ec4f0cc20f77cb342944b4ac068d171bd99ac6111c'
IDBITS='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9zZVf/y5L2ur583xxvz1/T2Vi2z3va9pX3zP98/5OzfvTP95365fqrK+f4993k9FHevX2+vv+gt/uU/3d3/Tvtebezvz7zzmK8zvjLnTcz9Fz/IXuc6kTv7/3Y03N+VZf+//83vu27f2pTvzu1JpXc3/6PPt/P//d3/+fHb3/dyxcb9/o+699931EmE9fUr30av7fl28u97XPs/c+rq+7RD7ibHrd3uqK//d/yyl/05FtS/05fm8u8s/v3qdW5S8vsXz/N18dZ//vtG/vv6q1n8byP+618fu+vmjTNf9Davb70p7nbsl1/S68q/W93v/xvb9wf/1dd/n50fj+NF/4v+T4/XkX0tGt3//5v+4SvabN7dvWdfp/ffrPV/nO/O+fUfmcXjW/v/X6F//7X7N++czb39pzzb/OXk76/w9//++2897HEcl3f2v24+v/+L3db////9fffW8PXP7x+vf+1tf/Nund/3q+7canj7/7779f9P4Xsb/bWtxPQc/rL0vJ73/cVO87NLq751//ff97f73V3H5q3qXl/v714a3bh/YPV//f+zvn2vv9/7tHu8d+e+fkn/14w4Pn6C+2H6d81hm7fPeYvFuW/45s//X7J7/V3Mc/bez9/7bv4f3/japruvqxX3/evPvbzydq36SCPvfm7v82zL1U7/r3YrW/1g/+Y2L29e6/OffUy+9Qlfdf7LK///TPd7vY83fb5ZN5vP7v/2nqtacBbhXn99d95e9T+1K8Vyxv70z19V9b+v8t585vN/vPeR+6+7YNWvXNerrPwa+e+qpwefb+3fr/3zKQu29v+Vuur/2/f092z0vvH2ff49y52vWeOfNv5f/Wq/+3Xpk6/TZb1X6/s2n37de+ndv+5Lelv/693Xo775c+23yGv/vqveyyvPLzw67e1ft3b+5vXN/2/6/Z/sv7cXIv+N29qb/7P7v7c6Pnfrjdz7InTVudHt9x7u0vvrWk+2VeO/u+H3g/u28f4fb+33dt/eV/73Ov+N/yTe5r7oPG3pt4f7e37/t//H39sc7esH55WKVfNW5ut3TbqT667dFloptsLd8z3J/8+f3/dnd2z2vy/vzpVH/f8f/mX6PL///99/+X532379/ODX7L//H/bn1Ofpn3XF/fXT2X58kf8ftjLH/cvt+I1ZZun/v/s9TRuH1yvXd/s8e+v13f/fK9/WvBef9V3O2/yy5ULH4ffn3z+Mm9A9Qs3u7e73/t/t3//+pY/7D7XNffJ4kvi993+X/i7tnvH/v+/1BTzuDc9nt72bxsb+//Zq0fInY+d6etJxJlazNrm7fmpvr+fj4c370VP//UVXPv4puUe+Fvi5cbf3bVe1//X8dFK/L/O+1H3q+e9zpGf/8Nd9621/++uU/z+V/8PnvDeTc6bq+zv/tL/v/v/8n7nPvX/93erZ76//fe/9OiML//1+vqf/O23/F7q81f8s3+PLb6/347/Z37+h3nF2u41/F/8/3mE5r/0Xn3/TtX//f/f91db7/RvhDC+6/bblccztf/fff77s3r1q+ex+zK7/e/3tnIqv33b6vG7a0ul++dQ/zcT/zJwnm5tr7z17Rt+9vmqc7PdW2vrni/NZo/tcm6z1v/1ue+f3a4P3++//sv/6Wi3Hey1937v98c9rzt949o63/yF+qfgqF10PbveKn131U1lC/F3t+4ct76H8v3//fGot3eeRO389H3i7/tpxfYjcx9t/yp2Hd9HdtoRXd+73Nn9k/rb7frht3evv1/pV2upgdlXTP/ehre7X6vlT/Y6x/8/zfa4W/3fFzq9vcafLybZeezHU627bv6v77dMP7GpPZt5+Ve//env9dvfa+lfE4md75u/D5dl3l+9/8FX97d//+9b/PP/3k27Tv+7v1/37ffrfd63Z//Npuyt7m+v9Fz/71yPd7e9xi5393V71/7pi93fVcuf93/+tL7rs+/25h+d+foD7dv1ccHd+sv3fnUnfvvyb5c7vtxrfcvftyb8e59Yf7P7+Pu+O29mv5/8r/v9c/3H+vgf++JzdPs9IOP//5xonFv/j8O6+fjzXPelb8cv/3/6Zvz9jab93+/Xa2jnzcqna5dO7vO9+79+Rp2/fp9nWP1XL/5ev39/ub/W8Q/rx+27T1z3/+eOCye99X9bde/8r3ePZe2Hv//vtGvPx30+of2Tl7f/SefJvyv/t/td3/Fv/uivr33/735eKe/8h7++Z31TON8zl8bnfor/l99ZOJ9vfy/9yI/9/B9rXv++OsH73Pr9/tfaU99EvvVvj63M//e78/D7/f8D/z9f/Vf7zPz9fd0t/6f6vZ5809f+r7eF2u84hfHcWn/f//uv3l+d+GvY4d/d+2+n+/L78s1+/f3+/n4f//t98eSfJV7bv/pw2+08/n3rfH/Xn1f/X/9y191d/t86f+Lrvqs5vvTR7r/5V/HLvqDb68Pt9evZ2/1uh/Wf8fd3+3+PNs3//fNLp//5v/sf//e7W09L+/v8/59t7xP5P1u3+31ffb/2yh782ftb12/buhb93+w76N/2bmu9bPV2ve757P39Zd/dT6x22r5H2cb6RfoP908+/6v7bddv53f+tzDmbu/1KO9/d9X+HP64b9ftipvD+s3SK/sf479pvPHv7u/7LN2Z9/H/z+3Wlv3vtmfc7qm2X77X7azq9P/zsx3lqf3qYf8xMbOx/ve5+q34/vp96+fmv/gHH5/7PW/9eMeZPt3lddgnb/qv1nnlNf2ra392//ddxw1tw7ipffn2vb/v3t35M1rfvncfv/13fY6dgLqv7t+V4vfW7d5dP95j3/+Cb7l7v+//H+f6cXstO6/SYevl53f7lfv+7bmdu4tXnnn+t3f85L3fasJnZZ/elD/8b3r/9/+T7iFCzn2/7n9pvOrOn/cf1r/VP349HrP58pbP/863/b88/2hYtb9HfD9rw97ll9bf6Gz+yO3h88//H7e/Vf3Mtv59+tNP8+1c3L//q8oq982e/x0a5+t26/0DF38/2ZpPxv/S0t/W3X7feqt59R0/V/erEdU66P////i0j96y208Or73v9X+T7tfv16f9f9Y+tXb1rX/yru+s//+39vf7/e2drdb7m1s7x82fvcsf662NXp121t37O/Sf3/fPPWZvtc7+b+5093ew33v9Vf/vNrs27f3b7/69fS/eP/n1fkez3e7/b321X32/sPXu++X++20s/rXKuzbsrjt8YM9frU+9n/R/9/53mu81fb559zpEG/f3b7L6B8s/nrS/p9Ltzv1k1gbfiuf8/v53/uXP/16vfsf+qKz/rpljKz7nRqvb3t+UG0X/39139f/q//f9Obv/v0dLk7t87n+1RmriSuyfz4q7R7yv2tdzSV/d6/1s5r5t9XXG/upv97/c9Hfzb5/95Ov77+6la+4Xr/Tfd1fr750Fld85+/9e/73e6e+/v/evV3P/4PrpuRNbL7fn2/09pHa36vf3cEZ8x3zv/q8bqd0Xt/c+l9XFepb/2h7K5/kVDz3R55ub79htzp+Q/mu+W+f3/3o+/+70c9xeX0/nQTv1Utq8x789N626nv3pc8xL9N8tdN8sf/a67i+Ua98uPfu//nP81/tq11Ny9CX8v855T//vu0XcFtn/z7/56f///b7n/9a+0/d/va/33b8+fbZLr9//f//z7+32dlu7/Xd+Xdhz37u363fzVPqXLP3r//v7//7i/73a/PM/q+f2Sl3fZu809328/dY77PrLXun29X//7JfWNn/+9+Fv9z/rfszbK3V73usr+f/9AeO/7xj8/3/A/9Zt297e/+tSe4gfLY1sna0+7/qfzfT/V/7Wz28/NC/5rYF5XbWvPG/rvnrdv/zd+/VX9do1fe3uLxVN602afV8Xe+9jLc/+nm6eH1vt+e4x9Pv/v/779q6r1t+v+u9XCr/jH+zWfvO//HyCu82n/6///v8/2/fXv3H/35v/nj1bv67l/Jeb/tLzPft07+17Ts563//fd5/K/va4+/1+32HfX+Pz/b/nW6vBV9+To45fuqdD5l/0NreO9a3tW+l0/Hv3+elb+3WsuY8/73/rGvEvlh968O7+fu/l/PPKn3GJ9O9wbHP8fN33r2v/Lul9x/Jdm3Eo39jvd/8sp+vrZM6Tvfwf33///2e5X1+7v7Lj/m/dt/Y32vv7x3f6jhb//Va3X/eb+TuXzH9//PU/8t/trpr77zbP/H0/LyvZW55ry979d34+Z2u/R2K/fU/vy2a5nZ5zdf/h915X8rGP9Ivf///tfy0mzHGr+N/c+Pfz//9n9+1zaU/ufC3+ny/urfz83L57x9rv385u9LTn27t71stJnK/77/3ojzeo+/+f/efNm3uzmlPPN9+vQ9zz9324fmqrxu/u6fLfe+2t3df/zfFzzs+377nrp/7tL9u53tPbb5Mf4dr+d93n/7ud572/3f7Pe/D79R/v7/h4i1W4fm2v0/u3u6V8Zv2K29dhvw2X7tdv/nf7z77/i3Xqf7/f95+8/b+Oq/onvkyf+o+/G38u9//rvthOU2vnM/8yvnn/T5Heev3cttn9haSvIjfvPjib/+/nv7s6NU+/s/L/Vdz7f//vfbrht/6N/9bf23aev+f+a/Q//Pd/3L/+363dQ='
