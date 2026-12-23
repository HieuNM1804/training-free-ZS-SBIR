"""Direct controlled intervention on EOT reads of a fixed prompt prefix."""
from .role_bpolar import t,np,io,nt,normalize,os,metric,pv,source
from baselines.text601_k8_sum import native_clip
from pathlib import Path
from torch.nn import functional as F
import json

def load(k,r,n):
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';assert io.sha(tok)==r['tok']
    ids=Path(__file__).with_name('native_ids.npy');assert io.sha(ids)==r['ids']
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'));assert io.sha(ck)==r['ck']
    raw=native_clip.build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    z=t.zeros(2,n,77,dtype=t.long)
    for side,tab in enumerate(json.loads(tok.read_bytes())['ids']):
        if k=='B':
            for j,row in enumerate(tab):z[side,j,:len(row)]=t.tensor(row)
        else:
            z[side,:,:5]=t.tensor(tab[0][:5]);z[side,:,5]=t.from_numpy(np.load(ids));z[side,:,6:8]=t.tensor([269,49407])
    assert t.equal(z[0,:,5:],z[1,:,5:]) and (z[:,:,:5]==z[:,:1,:5]).all()
    return raw,z.cuda()

def trace(raw,tok):
    rows=[];weights=[];err=[];basis=[]
    for z in tok.split(128):
        x=(raw.token_embedding(z)+raw.positional_embedding).transpose(0,1)
        seq=z.argmax(1);b=t.arange(len(z),device='cuda');L=[]
        for j,mod in enumerate(raw.transformer.resblocks):
            h=mod.ln_1(x);att=mod.attn
            q,k,v=[a.transpose(0,1).reshape(len(b),77,8,64).transpose(1,2) for a in F.linear(h,att.in_proj_weight,att.in_proj_bias).chunk(3,-1)]
            log=(q[b,:,seq,None,:]@k.mT).squeeze(2)/8
            prob=log.masked_fill(t.arange(77,device='cuda')>seq[:,None,None],-t.inf).softmax(-1)
            real=mod.attention(h);Y=F.linear((prob.unsqueeze(2)@v).reshape(len(b),512),att.out_proj.weight,att.out_proj.bias)
            if j==len(basis):basis.append(v[0,:,:5].contiguous().clone())
            err.append(t.stack([(v[:,:,:5]-basis[j]).abs().max(),(real[seq,b]-Y).abs().max()]))
            x=x+real;x=x+mod.mlp(mod.ln_2(x));L.append(prob[:,:,:5])
        rows.append(x[seq,b]);weights.append(t.stack(L,1))
    return t.cat(rows),t.cat(weights),t.stack(basis),t.stack(err).amax(0)

@t.inference_mode()
def run(k):
    io.setup();r,c=nt.cached();T=c['W' if k=='B' else 'N'].cuda();n=T.size(1);raw,z=load(k,r,n)
    H,W,V,E=[t.stack(x) for x in zip(*(trace(raw,tok) for tok in z))]
    def project(h):return normalize(raw.ln_final(h)@raw.text_projection,dim=-1)
    err=(project(H)-T).abs().max().item();print(E,err,flush=True);assert err<2e-5 and E.max()<5e-4
    m=W.sum(-1,True);assert (m>0).all();u=W/m
    lengths=z[0].argmax(1).cpu().numpy();rng=np.random.default_rng(42);I=np.arange(n);avg=t.empty_like(u)
    for l in np.unique(lengths):
        a=rng.permutation(np.where(lengths==l)[0]);I[a]=np.roll(a,1);avg[:,a]=u[:,a].mean(1,True)
    D=dict(lengths=lengths,I=I,E=E.cpu().numpy(),err=err)
    def pair(i):
        x=normalize((u[0]*u[1,i]).sqrt(),p=1,dim=-1)
        return t.stack([x,x[i.argsort()]])
    def change(x,name):
        delta=m*x-W;D['mass'+name]=delta.sum(-1).abs().max().item();assert D['mass'+name]<1e-6
        y=H.clone()
        for l,block in enumerate(raw.transformer.resblocks):
            a=t.einsum('snhj,shjd->snhd',delta[:,:,l],V[:,l]);y+=F.linear(a.flatten(2),block.attn.out_proj.weight)
        return project(y)
    q,g=[c[j].cuda() for j in 'qg'];lab=t.from_numpy(r['g']);y=lab[r['s']]
    def score(name,M):
        D['geom'+name]=t.stack([(M*T).sum(2).mean(1).mean(),(M[0]*M[1]).sum(1).mean()]).cpu().numpy()
        Q,G=(pv.query(pv.rebuild(*M),q,601,30.),g) if k=='B' else [(100*(X@A.T)).softmax(1) for X,A in zip((q,g),M)]
        D[name]=t.cat([metric.evaluate.batched_metrics((Q[i:i+64]@G.T).cpu(),y[i:i+64],lab,0,100) for i in range(0,len(y),64)]).numpy()
        print(name,D[name].astype(float).mean(0),D['geom'+name],flush=True)
    score('base',T)
    for name,x in [('same',pair(np.arange(n))),('wrong',pair(I)),('avg',avg)]:score(name,change(x,name))
    np.savez_compressed(io.OUT/('role_'+k.lower()+'eotpair.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__),**D)
if __name__=='__main__':run('B')
