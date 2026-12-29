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
    A=natural[0].softmax(-1);attended=u[0]+F.linear(pool(natural,table)+bv,W,att.out_proj.bias)
    extra=b.mlp(b.ln_2(attended))
    return native[0],t.cat([u[0].flatten(),extra.flatten(),A.flatten(),table.flatten()])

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
  q,d=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,perm)
  u=post(q);return t.cat([G@u,q,d]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

def crossings(scores,labels,pairs):
    # The worker has already exited. Accumulate signed log-score coefficients.
    kd=((t.stack(scores)+1)*.5).clamp(t.finfo(t.float32).eps,1)
    N=len(labels);cut=200 if k else N
    ids=kd.topk(cut).indices.view(-1,2,cut).cuda();kd=kd.view(-1,2,N).cuda();L=labels.cuda()
    co=t.zeros(len(pairs),N,dtype=t.float64,device='cuda');details=[]
    for j,(c,src,ii) in enumerate(pairs):
        neg=t.where(L!=c)[0];count=0;weight=0.;direct=0.
        for slot,sign in [(0,1.),(1,-1.)]:
            hit=t.where(L[ids[j,slot]]==c)[0];r=ids[j,slot,hit]
            if not len(hit):continue
            w=1/((1+hit.double())*len(hit));a,b=kd[j,slot],kd[j,1-slot]
            delta=scores[2*j+1-slot].cuda().double().log()-scores[2*j+slot].cuda().double().log()
            for p,z in zip(r.split(160),w.split(160)):
                win=(a[neg][None,:]>a[p,None])&(b[neg][None,:]<b[p,None]);counts=win.sum(1);loss=z*counts
                co[j,p]+=sign*loss;co[j,neg]-=sign*(z@win.double())
                count+=int(counts.sum());weight+=float(loss.sum());direct+=float((win*(delta[p,None]-delta[neg][None,:])*z[:,None]).sum())
        details.append([count,weight,direct])
    return co,t.tensor(details,dtype=t.float64,device='cuda')

def logmean(x,y):
    d=y.log()-x.log()
    return t.where(d.abs()<1.e-6,(x+y)*.5,(y-x)/d)

def bridge(u,T,P,co):
    # Recompute the unrounded score at the two endpoints, only for attribution.
    G=(90*(t.from_numpy(P[:,0].copy()).cuda()@T.T)).softmax(-1).double();T=T.double()
    prob=(90*(u@T.T)).softmax(-1);S=prob@G.T
    a,b=S.unbind(1);mass=(co*(b.log()-a.log())).sum(1);coeff=(co/logmean(a,b))@G
    A,B=prob.unbind(1);h=logmean(A,B);r=h*(coeff-(coeff*h).sum(1,keepdim=True)/h.sum(1,keepdim=True))
    return 90*(r@T),mass

def diagnose(z,W,bias,gain,beta,proj,eps,T,P,co,ct):
 from scipy.optimize import linear_sum_assignment
 Q,C,M,A,V=t.split(z.double().cuda(),[512,768,768,588,37632],dim=-1)
 A=A.view(-1,2,12,49);V=V.view(-1,2,12,49,64);H=(A.unsqueeze(-1)*V).sum(-2).flatten(-2)
 R=C+F.linear(H,W,bias)+M;sig=(center(R).square().mean(-1,keepdim=True)+eps).sqrt()
 U=(center(R)*gain+sig*beta)@proj;n=U.norm(dim=-1,keepdim=True);u=U/n
 diff=lambda x:x[:,1]-x[:,0]
 du=diff(u);d2=du.square().sum(1,keepdim=True);assert d2.min()>1e-14
 h,mass=bridge(u,T,P,co)
 w=2*(h-(h*u.mean(1)).sum(1,keepdim=True)*U.sum(1)/n.sum(1))/n.sum(1);g=w@proj.T;L=center(g*gain);B=(L@W).reshape(-1,12,64)
 def dot(x,y):return (x*y).sum(1)
 cl=dot(diff(C),L);mlp=dot(diff(M),L);bn=dot(diff(sig)*beta,g);total=dot(diff(H),L@W)
 T=(V*B[:,None,:,None,:]).sum(-1)
 a,b=A.unbind(1);r,s=T.unbind(1)
 # Each matrix entry is the contribution of matching patch i to patch j.
 mat=.5*((b*s).sum(1)[:,None,:]-(a*r).sum(1)[:,:,None]+r.transpose(1,2)@b-a.transpose(1,2)@s)
 diag=mat.diagonal(dim1=1,dim2=2).sum(1);vdiag=((s-r)*(a+b)*.5).sum((1,2))
 err=t.stack([(Q-u).abs().amax(),(mass-cl-mlp-bn-total).abs().max(),(vdiag+diag-total).abs().max()]);print('checks',err.tolist(),flush=True);assert err.max()<2e-5

 common=(s-r).mean(-1).sum(-1);weight=.5*(a+b);local=((s-r-(s-r).mean(-1,keepdim=True))*weight).sum((1,2))
 assert (common+local-vdiag).abs().max()<1e-6
 def rings(p):
  avg=t.stack([(s-r)[:,:,p==g].mean(-1) for g in p.unique()],-1)
  return (avg[:,:,p.unique(return_inverse=True)[1]]*weight).sum((1,2))
 idx=t.arange(49);rad=(idx//7-3)**2+(idx%7-3)**2
 ring=rings(rad.cuda());fake=rings(rad[t.randperm(49,generator=t.Generator().manual_seed(42))].cuda())
 ids=np.arange(49);r=(ids//7-3)**2+(ids%7-3)**2;groups=[ids[r==c] for c in np.unique(r)];stats=[]
 for m in mat.cpu().numpy():
  low=high=avg=0.
  for g in groups:
   sub=m[np.ix_(g,g)];low+=sub[linear_sum_assignment(sub)].sum();high+=sub[linear_sum_assignment(-sub)].sum();avg+=sub.sum()/len(g)
  stats.append([low,avg,high])
 lo,av,hi=t.tensor(stats,device='cuda',dtype=t.float64).T
 assert (lo<=diag+1e-9).all() and (diag<=hi+1e-9).all()
 return t.stack([cl,mlp,bn,total,diag,vdiag,lo,av,hi,total-hi,total-av,total-lo,total-2*hi,total-2*lo,mass,ct[:,0],ct[:,1],ct[:,2],common,local,ring,fake,common-local,total-hi-common,total-lo-common,ring-fake],1).cpu().numpy(),err.cpu().numpy()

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
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];scores=[];aps=[];h=[];detail=[];checks=[];tic=time.time()
  for c,s,ids in pairs:
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(4*(N+40268)),'<f4').copy());assert r.isfinite().all() and len(r)==N+40268
    v=metrics.evaluate_batch([(r[:N],c)],labels,200 if k else 0,200)[0];aps.append(float(v[0]));h.append(float(v[1]));detail.append(r[N:].clone());scores.append(r[:N].clone())
   if len(aps)%200==0:print(len(aps),time.time()-tic,flush=True)
  w.stdin.close();assert w.wait()==0
 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA
 S=t.jit.load(str(ck),map_location='cpu').state_dict()
 def w0(x):return S['visual.'+x].cuda().double()
 q='transformer.resblocks.11.attn.';W=w0(q+'out_proj.weight');bias=w0(q+'out_proj.bias')+W@w0(q+'in_proj_bias')[-768:]
 co,ct=crossings(scores,labels,pairs)
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)
 detail,checks=diagnose(t.stack(detail).reshape(-1,2,40268),W,bias,w0('ln_post.weight'),w0('ln_post.bias'),w0('proj'),1e-5,T,P,co,ct)
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
