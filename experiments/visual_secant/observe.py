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
    if n>1:return a
    d=pre(((fp-original).view(1,12,64)*t.eye(12,device=W.device).unsqueeze(-1)).reshape(12,-1)).double()
    c=(a+b).double()
    u=(2/(n0.norm()+n1.norm()))*(d-(d@c.T)*c/c.square().sum())
    v=u-(u@a.double().T)*a.double()
    return a,b,t.stack((v,u))

t.manual_seed(42);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
t.set_grad_enabled(False)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA==SHA
model=VisionTransformer(224,32,768,12,12,512)
model.load_state_dict({k[7:]:v for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')},strict=True)
model=model.float().eval().requires_grad_(False).cuda()
mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
def run(raw):return encode(model,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
chunks=[]
for batch in e.data.threaded_batches(e.Photos(photos),64,8,False):
 l=len(batch);chunks.append(run(t.cat([batch,batch[:1].expand(64-l,-1,-1,-1)]))[:l])
P=t.cat(chunks);assert P.shape==(17100,512)

def pairs(rk,glob):
 # Two strict total KD orders. Compute old and new loss on their intersection.
 pos,neg=glob
 rn=rk[:,neg];rp=rk[:,pos];r=rp.shape[1];n=rk.shape[1]
 a=rn[0,None,:]<rp[0,:,None];b=rn[1,None,:]<rp[1,:,None];both=a&b
 wt=rp.double().reciprocal()/r
 coeff=t.zeros(4,n,device='cuda',dtype=t.float64)
 labels=[a,b,both,both];tot=[]
 for k,mask in enumerate(labels):
  v=wt[k%2];num=mask.sum(1);tot.append(num.sum());coeff[k,pos]=v*num;coeff[k,neg]=-(v@mask.double())
 al=coeff[:,pos].sum(1)
 return t.stack([coeff[0],coeff[1],coeff[0]-coeff[2],coeff[1]-coeff[3],*coeff[2:]]),t.stack(tot),al

def ties(matrix,ok):
 ret=[]
 for f in matrix:
  neg=np.sort(f[~ok]);p=f[ok];ret.append((np.searchsorted(neg,p,'right')-np.searchsorted(neg,p)).sum())
 return ret

def test():
 for i in range(8):
  r=np.random.default_rng(i);n=37;ok=r.random(n)<.32
  x=np.stack([r.permutation(n)+1 for _ in range(2)]);idx=[t.tensor(np.flatnonzero(m),device='cuda') for m in (ok,~ok)]
  c,nums,L=pairs(t.tensor(x,device='cuda'),idx)
  w=np.zeros((6,n))
  for j in np.flatnonzero(ok):
   for k in np.flatnonzero(~ok):
    a,b=x[:,j]>x[:,k]
    for h,yes in enumerate([a,b,a and not b,b and not a,a and b,a and b]):
     if yes:
      v=1/(ok.sum()*x[h%2,j]);w[h,j]+=v;w[h,k]-=v
  np.testing.assert_allclose(c.cpu().numpy(),w,atol=1.e-12)
test();print('PASS pairs',flush=True)
cols=[4,6];n=len(g);err=0.;decomp=0.;ep=0.;sv=0.;U=t.zeros((25,2,12,512),dtype=t.double,device='cuda');V=t.zeros((25,6,512),device='cuda',dtype=t.double);D=t.zeros((25,2,12,6),dtype=t.double,device='cuda');hist=[];blocked=[e.INPUT/'sketch',e.INPUT,old/'paired.npz',root/'tf_sbir/data.py'];Pd=P.double();ix=[[t.tensor(np.flatnonzero(a),device='cuda') for a in (g==l,g!=l)] for l in range(25)]
with open('err','xb') as sink,launch(dest,Path('temp').resolve(),sink,blocked) as (w,proof):
 meta,h=e.index(w,photos);assert meta['checkpoint']==SHA and h==cfg['gallery'] and meta['modes']==m
 for j,path in enumerate(paths):
  raw,_=e.request(w,path,(len(m),n));y=int(z['class_ids'][j]);assert y==names.index(path.parent.name)
  if j==0:
   for k in range(16):assert e.digest(raw[k].numpy().tobytes())==rd(old/'first.json')[m[k]]['score_sha256']
  s=raw[cols];idx=e.ranked(s,n).numpy();top=e.ranked(s,200).numpy();rel=g==y
  assert np.array_equal(rel[top].sum(1),z['hits200'][j,cols]);left,right=[set(r[rel[r]]) for r in top]
  rank=t.tensor(1+idx.argsort(1),device='cuda');weights,num,L=pairs(rank,ix[y]);new=1-L[:2].cpu().numpy()
  err=max(err,float(np.max(abs(new-z['ap_all'][j,cols]))));assert err<1.e-6,err
  a,b,H=run(t.from_numpy(e.pixels(path)[None]));ep=max(ep,float(t.stack([(P*x).sum(1) for x in (a,b)]).sub(s.cuda()).abs().max()));assert ep<1.e-6,ep
  decomp=max(decomp,float((H[1].sum(0)-(b-a)).norm()));assert decomp<1.e-5,decomp
  Fq=weights@Pd;J=H@Fq.T;U[y]+=H;V[y]+=Fq;D[y]+=J
  sv=max(sv,float((J[1].sum(0)-weights@(s[1]-s[0]).cuda().double()).abs().max()));assert sv<2.e-6,sv
  hist.append([y,*num.tolist(),*L.tolist(),len(right-left),len(left-right),*ties(s.numpy(),rel),*ties(((s+1)/2).clamp(t.finfo(s.dtype).eps,1.).numpy(),rel),*J[0].sum(0).tolist()]);del s,raw,H,J,Fq,a,b,weights,rank
  if j==0 or (j+1)%500==0:print('PASS',j+1,ep,decomp,sv,flush=True)
 w.stdin.close();assert w.wait(timeout=60)==0
np.savez_compressed('obs.npz',U=U.cpu().numpy(),V=V.cpu().numpy(),D=D.cpu().numpy(),hist=np.array(hist))
Path('done.json').write_text(json.dumps(dict(n=len(paths),err=err,ep=ep,decomp=decomp,sv=sv,sha=sha(Path('obs.npz')),guard=proof['checks'],sec=time.monotonic()-start)))
