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
    i,j=perm;A=natural[0].softmax(-1).T;V=table[0].transpose(0,1)
    delta=((A[i]-A[j])[:,:,None]*(V[j]-V[i])).flatten(1)
    ref=pool(natural,table);swap=ar(ref+delta)
    J=t.arange(49,device=z.device).expand(4,49).clone();r=t.arange(4,device=z.device);ii=i[::294];jj=j[::294];J[r,ii]=jj;J[r,jj]=ii
    direct=ar((V[J]*A[None,:,:,None]).sum(1).flatten(1))
    return native[0],swap-native,(direct-swap[::294]).abs().max()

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
 G=post(P[:,0]);perm=edges()
 def score(raw):
  q,d,e=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,perm)
  u=post(q);return t.cat([G@u,u,d.flatten(),e.view(1)]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

def diagnose(b,u,G,labels,c,T,d):
 kd=(b+1)*.5;ids=kd.topk(200).indices;y=(labels[ids]==c).cuda();x=G[ids.cuda()]*u.cuda();dom=x.argmax(1);v=x.sum(1);err=(v-b[ids].cuda()).abs().max().item();assert err<2e-5
 D=90*d.cuda();X=(D@T[dom].T).double();mu=(D@T.mean(0)).double()[:,None];u=u.cuda();f=(D@(u@T)).double()[:,None]
 # Exact log partition changes for each internal readout, only for diagnosis.
 logu=u.log();A=t.cat([(Y@T.T+logu).logsumexp(1)for Y in D.split(128)])[:,None].double()
 def energy(Q):return Q.square().sum(0)
 score=t.stack([energy(X),energy(X-mu),energy(X-f),energy(X-2*mu),energy(X-A),energy(X+mu),u[dom].double()]);assert score.isfinite().all()
 i,j=t.where(y[:,None]&~y[None,:]&(dom[:,None]!=dom[None,:]));close=(v[i].log()-v[j].log()).abs()<.1
 test=kd[ids].cuda();inv=test[i]<test[j];win=(score[:,i]>score[:,j]).float()+.5*(score[:,i]==score[:,j]).float()
 win=t.cat([win,(win[1:6]-win[:1]).abs()]);rows=[]
 for m in [close,close&inv,inv,t.ones_like(inv)]:
  rows.append(t.cat([m.sum().reshape(1),win[:,m].sum(1)]))
 key=dom[i]*32875+dom[j];_,ix,cnt=t.unique(key[close],return_inverse=True,return_counts=True);rows.append(t.cat([cnt.nelement()*t.ones(1,device=u.device).cuda(),(win[:,close]/cnt[ix]).sum(1)]))
 return t.stack(rows).cpu().numpy(),err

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
  T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);G=(90*(t.from_numpy(P[:,0].copy()).cuda()@T.T)).softmax(-1)
  for c,s,ids in pairs:
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(4*(N+32875+1176*512+1)),'<f4').copy());b=r[:N];u=r[N:N+32875];assert r.isfinite().all()
    val=metrics.evaluate_batch([(b,c)],labels,200 if k else 0,200)[0];aps.append(float(val[0]));h.append(float(val[1]));d,err=diagnose(b,u,G,labels,c,T,r[N+32875:-1].view(1176,512));detail.append(d);checks.append((err,r[-1].item()))
   if len(aps)%200==0:print(len(aps),time.time()-tic,flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
