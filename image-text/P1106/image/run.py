from pathlib import Path as P
import sys,os,time,json,hashlib,re
root=P(__file__).resolve().parent
sys.path[:0]=[str(root/'audit'),str(root)]
from guard import deny_ipc
import ctypes as c, socket, errno
# Allow CUDA local driver IPC at startup. Refuse creation of IP sockets in parent and children.
def offline():
    sec=c.CDLL('libseccomp.so.2');sec.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(sec.seccomp_init(0x7fff0000));assert ctx
    class Cmp(c.Structure):
        _fields_=[('arg',c.c_uint),('op',c.c_uint),('a',c.c_uint64),('b',c.c_uint64)]
    for domain in (socket.AF_INET,socket.AF_INET6):
        assert sec.seccomp_rule_add_array(ctx,0x50000|errno.EACCES,sec.seccomp_syscall_resolve_name(b'socket'),1,c.byref(Cmp(0,4,domain,0)))==0
    assert sec.seccomp_load(ctx)==0
    sec.seccomp_release(ctx)
    for domain in (socket.AF_INET,socket.AF_INET6):
        try:socket.socket(domain)
        except PermissionError:continue
        raise RuntimeError('offline restriction not applied')
    return ['AF_INET','AF_INET6']
blocked_net=offline()
from launch import manifest,stage,launch,SHA
from experiments.one_sketch import evaluate as e
from experiments.one_sketch.strict86 import measure
import probe as audit
np,t=e.np,e.torch
t.set_num_threads(1)
part=int(sys.argv[1]); assert part in (1,2)
out=root.parent/f'split{part}'
out.mkdir()
lock=json.loads((root/'lock92.json').read_bytes());assert manifest(root)==lock
names=sorted(e.data.UNSEEN_CLASSES[f'sketchy_{part}'])
photos,queries=[sorted(map(P,e.data.collect_paths(e.INPUT,names,k)[0])) for k in ('photo','sketch')]
assert (len(names),len(photos),len(queries))==[(25,17100,14179),(21,12552,12694)][part-1]
if part==1: assert (photos,queries)==e.ext1_paths(names,True)
ids=lambda ps:[p.relative_to(e.INPUT).as_posix() for p in ps]
rng=np.random.default_rng(42)
pilot=json.loads((root/f'pilot{part}.json').read_bytes())
selected=np.array(pilot['selected'])
assert len(selected)==12*len(names) and len(np.unique(selected))==len(selected)
phmap={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
assert len(phmap)==len(photos)
info=dict(names=names,nphoto=len(photos),nquery=len(queries),seed=42,selected=selected.tolist(),denied=blocked_net,torch=t.__version__,numpy=np.__version__,ids_sha=[e.digest('\n'.join(ids(ls)).encode()) for ls in (photos,queries)],config=e.digest((root/'lock92.json').read_bytes()))
assert pilot['ids_sha']==info['ids_sha']
e.save(out/'check.json',info)
print('coverage',part,len(selected),flush=True)
# Evaluator-only posthoc replay after P1104 was closed.
from experiments.one_sketch import worker
from experiments.one_sketch.visual import VisionTransformer
prior=root.parent.parent/'ph1104a'/out.name
assert (prior/'done.json').is_file()
old=prior/f'{len(selected):05}.npz'
assert e.digest(old.read_bytes())==json.loads(old.with_suffix('.json').read_bytes())['sha']
ref=dict(np.load(old,allow_pickle=False));np.testing.assert_array_equal(ref['index'],selected)
assert list(ref['modes'][[25,28]])==['P376','Cross']
t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False;t.manual_seed(42)
t.set_grad_enabled(False)
ck,=P('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert e.digest(ck.read_bytes())==worker.CHECKPOINT_SHA
full=t.jit.load(str(ck),map_location='cpu').state_dict();T,_=worker.banks(full,3610)
v=VisionTransformer(224,32,768,12,12,512);v.load_state_dict({k[7:]:x for k,x in full.items()if k.startswith('visual.')},strict=True);del full
v=v.float().eval().requires_grad_(False).cuda();assert not any(p.requires_grad for p in v.parameters())
hash0=hashlib.sha256();it=iter(e.data.threaded_batches(e.Photos(photos),64,8,False))
def receive(n):
    x=next(it);assert n==x.numel();hash0.update(x.numpy().tobytes());return x
worker.receive=receive
ix=worker.Index(v,len(photos),T,None);assert hash0.hexdigest()==pilot['rgb']
gallery=t.tensor([names.index(p.parent.name)for p in photos]);G=gallery.numpy();n=len(G)

perms=[]
for seed in (42,43,44):
 r=np.random.default_rng(seed);within=np.arange(n);groups=[]
 for c0 in r.permutation(len(names)):
    ids=r.permutation(np.where(G==c0)[0]);groups.append(ids)
    within[ids]=np.roll(ids,int(r.integers(1,len(ids))))
 groups=np.concatenate(groups);outside=np.arange(n);m=max(np.bincount(G))
 outside[groups]=np.roll(groups,int(r.integers(m,n-m+1)))
 assert (within!=np.arange(n)).all() and (G[within]==G).all() and (G[outside]!=G).all()
 perms.extend([within,outside])
assert all(np.array_equal(np.sort(q),np.arange(n))for q in perms)
AP=[];hashes=[];changes=[];perms=t.tensor(np.stack(perms),device='cuda');bank=ix.gallery[0]
print('photo ready',n,flush=True)
with t.inference_mode():
 for j,u in enumerate(selected):
    x=t.from_numpy(e.pixels(queries[u])).unsqueeze(0)
    f,g,read_pair=ix.encode(ix.rgb(x),query=True)
    score0=bank@ix.words(g[0])[0]
    chunks=[];scores=[]
    for k in range(0,n,512):
        Q=ix.photo_q[k:k+512];num=len(Q)
        if num<512:Q=t.cat([Q,Q[:1].expand(512-num,-1,-1)])
        h=ix.words(read_pair(Q)[0])[:num]
        chunks.append(h);scores.append((h*bank[k:k+num]).sum(-1))
    actual=t.cat(scores);post=t.cat(chunks);del chunks
    placebo=t.stack([t.cat([(post[perm[k:k+512]]*bank[k:k+512]).sum(-1) for k in range(0,n,512)]) for perm in perms]);del post
    rows=t.cat([score0[None],actual[None],placebo]).cpu()
    label=names.index(queries[u].parent.name);assert label==ref['label'][j]
    metrics=e.evaluate(rows,label,gallery);AP.append(metrics);hashes.append(e.digest(rows.numpy().tobytes()))
    changes.append((rows[2:]>rows[1]).float().mean(1).numpy())
    if (j+1)%60==0:print('sealed',j+1,flush=True)
f=out/f'{len(selected):05}.npz';np.savez_compressed(f,ap=AP,idx=selected,y=ref['label'],sha=hashes,above=changes)
e.save(out/'done.json',dict(sha=e.digest(f.read_bytes()),prior=e.digest(old.read_bytes())))
print('complete',flush=True)
