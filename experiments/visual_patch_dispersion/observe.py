import os,sys,ctypes as c,json,hashlib,time
from pathlib import Path
lib=c.CDLL('libseccomp.so.2');lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x7fff0000))
for n in [b'connect',b'sendto',b'sendmsg',b'sendmmsg']:
 assert lib.seccomp_rule_add(ctx,0x5000d,lib.seccomp_syscall_resolve_name(n),0)==0
assert lib.seccomp_load(ctx)==0
start=time.monotonic();i=int(os.environ['CUDA_VISIBLE_DEVICES']);root=Path('/kaggle/working/visual109')/str(i)/'image'
rd=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cfg=rd(Path('../lock.json'));old=root/'full';sys.path[:0]=[str(root),str(root/'audit')]
assert sha(old/'paired.npz')==cfg['hash'][i];assert rd(root/'lock92.json')==cfg['files']
from launch import stage,launch,SHA
from experiments.one_sketch import evaluate as e
np,t=e.np,e.torch;t.set_num_threads(1);names=sorted(e.data.UNSEEN_CLASSES['sketchy_1']);photos,paths=e.ext1_paths(names,True);paths=paths[i::2]
g=np.array([names.index(x.parent.name) for x in photos]);dest=Path('clean').resolve();m=stage(root,dest,cfg['files']);assert m==list(e.MODES)
z=dict(np.load(old/'paired.npz',allow_pickle=False));assert z['modes'].tolist()==m
assert [x.relative_to(e.INPUT).as_posix() for x in paths]==z['sketches'].tolist()
import re
idx0={(q.parent.name,q.stem):j for j,q in enumerate(photos)};assert len(idx0)==len(g)==17100
full=sorted(e.data.UNSEEN_CLASSES['sketchy_1']);assert full==names
counts=np.bincount([names.index(k.parent.name) for k in e.ext1_paths(names,True)[1]]);assert counts.sum()==14179
from experiments.one_sketch.worker import VisionTransformer,CHECKPOINT_SHA,CLIP_MEAN,CLIP_STD
assert sha(Path('../observe.py'))==cfg['observer']
"""P109, isolate the last-block readout on an unchanged patch table."""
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
    for i in range(10):
        seq=blocks[i](seq)
    b=blocks[10]
    prev=seq+b.attention(b.ln_1(seq))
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
    def pre(x):return (center(F.linear(x,W))*v.ln_post.weight)@v.proj
    n0,n1=pre(original),pre(fp)
    a,b=F.normalize(n0),F.normalize(n1)
    assert n==1
    def stat(logit,m,y,x):
        alpha=logit.softmax(-1)
        wm=alpha.unsqueeze(-1)*(table-m.reshape(1,12,1,64))
        g=pre(wm.transpose(1,2).reshape(49,768)).double()/x.norm()
        proj=g@y.double().T
        c=alpha.square().sum(-1).mean();r=proj.square().sum()
        return t.stack((c,g.square().sum()-r,r,g.sum(0).norm()))
    return t.cat([a,b]),t.stack([stat(natural,original,a,n0),stat(base,fp,b,n1)])
t.manual_seed(42);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
t.set_grad_enabled(False)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA==SHA
model=VisionTransformer(224,32,768,12,12,512)
model.load_state_dict({k[7:]:v for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')},strict=True)
model=model.float().eval().requires_grad_(False).cuda()
mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
def run(raw):return encode(model,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
prev=Path('/kaggle/working/visual126')/str(i)
assert sha(prev/'vectors.npy')==rd(prev/'done.json')['vec']
X=np.load(prev/'vectors.npy',mmap_mode='r');assert len(X)==len(paths)
obs=[];err=0.
for j,p in enumerate(paths):
 v,q=run(t.from_numpy(e.pixels(p)[None]));err=max(err,np.abs(v.cpu().numpy()-X[j,:2]).max());assert err<1e-6
 obs.append(q.cpu().numpy())
 if j%2000==0:print(j,float(err),flush=True)
o=np.array(obs);assert np.isfinite(o).all() and o[:,:,:3].min()>=0 and o[:,:,3].max()<1e-5
np.savez_compressed('obs.npz',stat=o)
Path('done.json').write_text(json.dumps(dict(n=len(paths),err=float(err),zero=float(o[:,:,3].max()),vec=sha(prev/'vectors.npy'),sha=sha(Path('obs.npz')),sec=time.monotonic()-start)))
