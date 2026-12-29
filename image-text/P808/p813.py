from pathlib import Path
import numpy as np,torch as t,sys,json,hashlib,subprocess as sp,time
from experiments.one_sketch.worker import CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict
from experiments.one_sketch.paths import center
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def edges():
    return t.triu_indices(49,49,offset=1,device='cuda')
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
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
    w=base.softmax(-1)
    route=ar(pool(base,table))
    native=ar(pool(natural,table))
    A=natural.softmax(-1)
    mu=pool(natural,table)
    y=u[0]+F.linear(mu+bv,W,att.out_proj.bias);y=y+b.mlp(b.ln_2(y))
    C=(A.unsqueeze(-1)*(table-mu.view(1,12,1,64))).transpose(1,2).reshape(49,768)
    scale=(center(y).square().mean()+v.ln_post.eps).sqrt()*(v.ln_post(y)@v.proj).norm()
    D=(center(F.linear(C,W))*v.ln_post.weight)@v.proj/scale
    return route[0],native[0],D

@t.inference_mode()
def worker():
 N=int(sys.argv[3]);ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA
 w=t.jit.load(str(ck),map_location='cpu').state_dict()
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 del w
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
 P=t.from_numpy(np.frombuffer(sys.stdin.buffer.read(N*2*512*4),'<f4').copy().reshape(N,2,512)).cuda()
 def post(x):return (90*(x@T.T)).softmax(-1)
 G=post(P[:,0])
 perm=t.rand((49,len(T)),generator=t.Generator().manual_seed(42)).argsort(0).cuda()
 def score(raw):
  dd,q,D=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
  L=90*(q@T.T);Z=90*(D@T.T);p=L.softmax(0);orig=p.sort(descending=True).values
  def margin(z):
   a=L-z;return (a-a.amax(1,keepdim=True)).amin(0)
  m=margin(Z);checks=[D.sum(0).abs().max(),(margin(Z.flip(0))-m).abs().max()]
  rows=[post(dd),p]
  for logits in [m,margin(Z.gather(0,perm)),L-Z.amax(0),margin(-Z)]:
   j=logits.argsort(descending=True,stable=True);rows.append(t.zeros_like(p).scatter_(0,j,orig))
  rows.append(m.softmax(0));tops=t.stack([r.topk(32).indices for r in rows]);assert t.equal(rows[2].sort(descending=True).values,orig)
  return t.cat([*[G@r for r in rows],tops.flatten().float(),t.stack(checks)]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
 def collect(mode):
  paths=sorted(map(Path,data.collect_paths(INPUT,C,mode)[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta[{'sketch':'qsha','photo':'psha'}[mode]];return paths
 paths=collect('sketch');ph=collect('photo');bank={(x.parent.name,x.stem):i for i,x in enumerate(ph)}
 cache=json.loads(Path('cache.json').read_text());assert sha(Path('p.bin'))==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N][:,[0,2]]
 labels=t.from_numpy(np.load('labels.npz')['p']);assert len(labels)==N and [C[i]for i in labels]==[x.parent.name for x in ph]
 groups={};pairs=[]
 for i in sorted(range(len(paths)),key=lambda j:hashlib.sha256(('767:'+paths[j].parent.name+'/'+paths[j].name).encode()).digest()):
  f=paths[i];key=(f.parent.name,f.stem.rsplit('-',1)[0]);
  if key in bank:groups.setdefault(bank[key],[]).append(i)
 for c in range(len(C)):
  choose=[(c,s,b[:2])for s,b in groups.items() if labels[s]==c and len(b)>1][:20];assert len(choose)==20;pairs.extend(choose)
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];aps=[];h=[];detail=[];checks=[];tic=time.time()
  for c,s,ids in pairs:
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();z=t.from_numpy(np.frombuffer(w.stdout.read(4*(7*N+226)),'<f4').copy());assert z.isfinite().all();r=z[:7*N].view(7,N);checks.append(z[-226:].numpy())
    val=metrics.evaluate_batch([(row,c)for row in r],labels,200 if k else 0,200);aps.append(val[:,0].numpy());h.append(val[:,1].numpy())
    kd=((r+1)*.5).clamp(t.finfo(r.dtype).eps,1.);bits=t.zeros_like(kd,dtype=t.bool);bits.scatter_(1,kd.topk(200).indices,True);pos=labels==c
    order=kd.topk(N).indices.argsort(1).cuda();neg=order[:,~pos];counts=t.zeros((7,2),device='cuda',dtype=t.long)
    for pp in order[:,pos].split(128,1):
     win=pp[:,:,None]<neg[:,None,:];counts[:,0]+=(win&~win[1]).sum((1,2));counts[:,1]+=(~win&win[1]).sum((1,2))
    data=[l+[int((pos&bits[i]&~bits[1]).sum()),int((pos&~bits[i]&bits[1]).sum())]for i,l in enumerate(counts.tolist())]
    detail.append(data)
   if len(aps)%200==0:print(len(aps),time.time()-tic,flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
