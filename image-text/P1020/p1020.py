from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    if len(rgb)==1:
        groups=[];diverse=[]
        for membership in perm:
            out=[]
            for c in (0,1):
                tokens=seq[0,membership==c];diverse.append(len(t.unique(tokens,dim=0))/len(tokens))
                z=t.cat([v.class_embedding[None,None]+v.positional_embedding[:1],(seq+v.positional_embedding[1:])[:,membership==c]],1)
                x=v.ln_pre(z).transpose(0,1)
                for b in v.transformer.resblocks[:11]:x=b(x)
                b=v.transformer.resblocks[11];u=b.ln_1(x)
                l=x[:1]+b.attn(u[:1],u[1:],u[1:],need_weights=False)[0]
                out.append(F.normalize(v.ln_post(l+b.mlp(b.ln_2(l)))[0]@v.proj,dim=-1))
            groups.extend(out)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for b in blocks[:11]:seq=b(seq)
    u=seq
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

    c=F.linear(norm[0],wv).reshape(n,12,64)
    selfkey=F.linear(norm[0],wk).reshape(n,12,64)
    g=t.sigmoid((q*selfkey).sum(-1)/8-t.logsumexp(natural,-1)).unsqueeze(-1)
    m=pool(natural,table).reshape_as(c)
    low=(1-g)*m
    native=read(native[0]);check=ar((low+g*c).flatten(1))
    f50=ar(pool(route(norm.transpose(0,1)),F.linear(norm.transpose(0,1),wv).reshape(n,50,12,64).transpose(1,2)))
    v=t.stack([native,ar(low.flatten(1)),ar((m+g*c).flatten(1)),ar(m.flatten(1)),f50,ar(pool(base,table))],1)
    stats=t.cat([g[...,0],m.norm(dim=-1),c.norm(dim=-1),F.cosine_similarity(m,c,dim=-1),(native-check).abs().amax(-1,keepdim=True)],-1)
    if n==1:return t.cat([v[0],*groups]),diverse
    return t.cat([v.flatten(1),stats,u[0],m.flatten(1),c.flatten(1)],1)
D=6*512+49+3*768
@t.inference_mode()
def worker():
 from pathlib import Path
 import numpy as np, torch as t, sys, hashlib,json,time
 from torch.nn.functional import normalize
 from experiments.one_sketch.visual import Transformer,LayerNorm
 from experiments.one_sketch.worker import CHECKPOINT_SHA,restrict
 from tf_sbir import metrics
 t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
 k=int(sys.argv[1]);root=Path(__file__).resolve().parent;N=int(sys.argv[3])


 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 del w
 parity=t.arange(49)%2;part=t.stack([parity,parity[t.randperm(49,generator=t.Generator().manual_seed(42))]]).cuda()
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,part)
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);H=t.zeros(N,len(T),device='cuda')
 def post(x):return (90*(x@T.T)).softmax(-1)
 read(t.ones(8,224,224,3,dtype=t.uint8))
 def score(x):
  if x.shape!=(1,224,224,3) or x.dtype!=t.uint8:raise ValueError()
  v,d=read(x);Y=post(v[6:]);e=(Y*Y.clamp_min(1e-30).log()).sum(1)
  return t.cat([(post(v[:6])@H.T)[[3,5]],Y@H.T]).contiguous().cpu().numpy().tobytes()+np.array([d,e.cpu().tolist()],'<f4').tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));guards=restrict()
 try:score(t.zeros(2,224,224,3,dtype=t.uint8));raise AssertionError()
 except ValueError:pass
 try:open(__file__);raise AssertionError()
 except PermissionError:pass
 print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=guards,two='denied',files='denied')),flush=True)
 photos=t.empty(N,512,device='cuda')
 for i in range(0,N,8):photos[i:i+8]=read(receive(8*PIXELS))[:min(8,N-i),2560:3072]
 for i in range(0,N,32):H[i:i+32]=post(photos[i:i+32])
 del photos
 while sys.stdin.buffer.read(1):sys.stdout.buffer.write(score(receive(PIXELS)));sys.stdout.buffer.flush()
@t.inference_mode()
def evaluate():
 global cut
 start=time.time();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix() for x in photos).encode()).hexdigest()==meta['psha'];i=0
  for x in data.threaded_batches(Photos(photos),8,3,False):
   raw=x.numpy().tobytes();h.update(raw);w.stdin.write(raw if len(x)==8 else raw*2);w.stdin.flush();i+=len(x)
  assert h.hexdigest()==meta['gallery'] and i==N;print('gallery OK')
  cut=200 if k else N;eps=np.array([.05,np.log(2)]);out=[];checks=[];b=np.load('p931b.npz');replay=[];inds={int(i):j for j,i in enumerate(b['idx'])};assert len(paths)==[14179,12694][k]
  evidence=[];records=[];ix=b['idx']
  for j in ix:
   w.stdin.write(b'1'+pixels(paths[j]).tobytes());w.stdin.flush();s=t.from_numpy(np.frombuffer(w.stdout.read(6*N*4),'<f4').copy().reshape(6,N));assert s.min()>0 and s.isfinite().all()
   evidence.append(np.frombuffer(w.stdout.read(32),dtype="<f4").copy().reshape(2,2,2))
   pairs=[(v,int(y[j])) for v in s]
   values=t.stack([metrics.evaluate_batch(pairs,labs,c,p) for c,p in [(0,100),(200,200)]]).numpy()
   assert values.shape==(2,6,2) and np.isfinite(values).all()
   out.append(values);replay.append(np.max(abs(values[k,:2,0]-b['ap'][inds[j],[3,5]])))
   scores=s.cuda();label=(labs==int(y[j])).cuda();Z=(1+scores)*.5;order=Z[0].cpu().topk(cut).indices.cuda();r=t.where(label[order])[0];pos=order[r];neg=t.where(~label)[0];stats=t.zeros(2,2,5,device='cuda',dtype=t.float64)
   for startp in range(0,len(pos),96):
    ids=pos[startp:startp+96];pair_weight=1/((1+r[startp:startp+96].double())*len(pos));delta=Z[:,ids,None]-Z[:,None,neg];logs=scores[0,ids].double().log()[:,None]-scores[0,neg].double().log()[None,:]
    for err,sign in enumerate([1,-1]):
     valid=(delta[0]*sign>0)&(logs*sign>.05);g=delta[2:]*sign<0
     for band,fl in enumerate([logs.abs()<=np.log(2),logs.abs()>np.log(2)]):
      m=valid&fl
      strict=delta[2:]*sign>0
      counts=t.stack([x.sum(1) for x in (m,m&g[0]&strict[1],m&g[1]&strict[0],m&g[2]&strict[3],m&g[3]&strict[2])]);stats[band,err]+=counts.double()@pair_weight
   records.append(stats.cpu().numpy());assert sum(records[-1][:,1,0])<=1-values[k,0,0]+1e-5
   if len(out)%200==0:print(len(out),max(replay),flush=True)
  w.stdin.close();assert w.wait(timeout=45)==0
 np.savez_compressed('p1020.npz',code=sha(__file__),ref=sha('p931b.npz'),y=y[ix],idx=ix,evidence=evidence,records=records,out=out,err=replay,guard=str(info['guard']),elapsed=time.time()-start);print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
