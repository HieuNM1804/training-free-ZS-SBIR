from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def encode(v,rgb,T):
    assert len(rgb)==1
    x=v.conv1(rgb).flatten(2).transpose(1,2)[0]
    x=t.cat([v.class_embedding[None],x])+v.positional_embedding
    g=t.arange(49,device=x.device)%2
    if MODE=='random':g=g[t.randperm(49,generator=t.Generator().manual_seed(42))]
    mask=t.zeros(50,50,dtype=t.bool,device=x.device)
    if MODE!='dd':mask[1:,1:]=g[None]!=g[:,None]
    bias=t.zeros_like(mask,dtype=x.dtype).masked_fill(mask,-t.inf)
    seq=v.ln_pre(x)[:,None];blocks=v.transformer.resblocks
    for b in blocks[:11]:
        b.attn_mask=bias;seq=b(seq)
    b=blocks[11];norm=b.ln_1(seq);init=v.ln_pre(x[:1]);att=b.attn
    y=att(b.ln_1(init)[:,None],norm[1:],norm[1:],attn_mask=None,need_weights=False)[0]+seq[:1]
    out=v.ln_post(y+b.mlp(b.ln_2(y)))[:,0]@v.proj
    return F.normalize(out,dim=1)@T.T
D=1*32875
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
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,T)
 read(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=restrict())),flush=True)
 while sys.stdin.buffer.read(1):
  sys.stdout.buffer.write(read(receive(PIXELS)).cpu().numpy().tobytes());sys.stdout.buffer.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N),MODE],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  idx=meta['idx'];a=np.memmap('map'+MODE+'.bin',mode='w+',shape=(len(idx),32875),dtype='<f4')
  for j,t0 in enumerate(idx):
   w.stdin.write(b'1'+pixels(paths[t0]).tobytes());w.stdin.flush();a[j]=np.frombuffer(w.stdout.read(4*D),'<f4')
  w.stdin.close();assert w.wait(timeout=45)==0
 a.flush();assert np.isfinite(a).all();return a

if __name__=='__main__':
 if len(sys.argv)>2:
  MODE=sys.argv[4];worker()
 else:
  a=np.load('p933.npz');b=np.load('p934.npz');w=a['words'].astype(int);scores=[];control=[];hashes=[]
  sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
  assert str(b['ref'])==sha('p933.npz')
  for MODE in ['dd','parity','random']:
   z=evaluate();scores.append(np.take_along_axis(z[:,None,:],w,axis=2));control.append(np.take_along_axis(z,b['tops'][:,0].astype(int),axis=1));hashes.append(sha('map'+MODE+'.bin'));print(MODE,flush=True)
  delta=abs(scores[0]-b['full'][:,0]).max();print('check',delta);assert delta<1e-5
  np.savez_compressed('p935.npz',idx=a['idx'],y=a['y'],code=sha(__file__),ref=sha('p934.npz'),maps=hashes,err=delta,scores=scores,control=control);print('done')
