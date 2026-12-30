"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
import tabulate
import numpy as np
import cv2

from torch.nn.functional import normalize


from hashlib import sha256

PIXELS = 224 * 224 * 3
MODES=['DINOv2-B14','FP','NP','FP-LS','NP-LS']
ROOT=Path('/kaggle/working/dino1056/models')
CK={'v2b':'0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'}
CHECKPOINT_SHA=CK['v2b']
def restrict():
    # Only the worker itself. All model, CUDA and Python resources are warm.
    lib = ct.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(lib.seccomp_init(0x7fff0000))
    if not ctx: raise RuntimeError('seccomp_init')
    names = 'open openat openat2 creat socket connect execve execveat ptrace process_vm_readv pidfd_getfd io_uring_setup'.split()
    for name in names:
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EACCES, number, 0):
            raise RuntimeError(name)
    if lib.seccomp_attr_set(ctx, 4, 1): raise RuntimeError('thread sync')
    if lib.seccomp_load(ctx): raise RuntimeError('seccomp_load')
    lib.seccomp_release(ctx)
    for path in ['/kaggle/input', '/proc/self/environ', '/kaggle/working', __file__]:
        try: os.open(path, os.O_RDONLY)
        except PermissionError: continue
        raise RuntimeError('read access after freeze')
    return names


def receive(n):
    raw = sys.stdin.buffer.read(n)
    if len(raw) != n: raise EOFError('short frame')
    return t.frombuffer(bytearray(raw), dtype=t.uint8).view(-1,224,224,3)



def dinoload():
    os.environ['XFORMERS_DISABLED']='1'
    sys.path.insert(0,str(ROOT))
    from dinov2.hub.backbones import dinov2_vitb14
    p=ROOT/'v2b.pth'
    assert sha256(p.read_bytes()).hexdigest()==CHECKPOINT_SHA
    m=dinov2_vitb14(pretrained=False)
    m.load_state_dict(t.load(p,map_location='cpu',weights_only=True),strict=True)
    assert m.num_register_tokens==0 and len(m.blocks)==12
    return m.float().eval().requires_grad_(False).cuda()

class Index:
    def __init__(self,model,count):
        self.m=model
        self.norms=[t.tensor(x,device='cuda')[:,None,None] for x in ([.485,.456,.406],[.229,.224,.225])]
        chunks=[]
        for start in range(0,count,64):
            n=min(count-start,64)
            raw=receive(PIXELS*n)
            if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
            chunks.append(tuple(x[:n] for x in self.encode(raw)))
        self.gallery=[t.cat(c) for c in zip(*chunks)]
        assert [m.shape[1] for m in self.gallery]==[768]*5
        assert all(t.isfinite(m).all() for m in self.gallery)

    def encode(self,x):
        rgb=x.cuda().permute(0,3,1,2).contiguous().float()/255
        m=self.m
        x=m.prepare_tokens_with_masks((rgb-self.norms[0])/self.norms[1])
        n=len(x)
        assert x.shape==(n,257,768)
        initial=x[:1,:1]
        for k in range(11):x=m.blocks[k](x)
        b=m.blocks[11]
        native=m.norm(b(x))[:,0]
        import torch.nn.functional as F
        att=b.attn
        wq,wk,wv=att.qkv.weight.chunk(3)
        z=b.norm1(x)
        def heads(y):return y.reshape(len(y),-1,12,64).transpose(1,2)
        keys=heads(F.linear(z[:,1:],wk))
        values=heads(F.linear(z[:,1:],wv))
        def read(q_input):
            q=heads(F.linear(q_input,wq,att.qkv.bias[:768]))
            a=((q@keys.transpose(-1,-2))*att.scale).softmax(-1)
            return F.linear((a@values).reshape(n,768),att.proj.weight)
        def unit(y):
            return normalize((y-y.mean(-1,keepdim=True))*m.norm.weight,dim=-1)
        fp=read(b.norm1(initial))
        npatch=read(z[:,:1])
        return (normalize(native,dim=-1),unit(fp),unit(npatch),unit(b.ls1(fp)),unit(b.ls1(npatch)))

    def scores(self,x):
        query=self.encode(x)
        return t.stack([(v*q[0]).sum(-1) for v,q in zip(self.gallery,query)]).contiguous().cpu()

@t.inference_mode()
def retrieve_one(sketch_rgb,index,frozen_config):
    if frozen_config != tuple(MODES) or sketch_rgb.shape!=(224,224,3) or sketch_rgb.dtype!=t.uint8:
        raise ValueError('one HWC sketch and locked config required')
    return index.scores(sketch_rgb.unsqueeze(0))

@t.inference_mode()
def main():
    start=time.monotonic()
    cv2.setNumThreads(1); t.manual_seed(42); t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    model=dinoload()
    assert not any(p.requires_grad for p in model.parameters())
    n,=struct.unpack('<I',sys.stdin.buffer.read(4))
    index=Index(model,n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(dinochecks=CK,modes=MODES,encoder="visual_only",photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    meta['denied']=restrict()
    print(json.dumps(meta),flush=True)
    while header:=sys.stdin.buffer.read(4):
        size,=struct.unpack('<I',header)
        if size!=PIXELS:
            sys.stdin.buffer.read(size)
            print('REJECT',flush=True)
            continue
        sys.stdout.buffer.write(retrieve_one(receive(size)[0],index,tuple(MODES)).numpy().tobytes())
        sys.stdout.buffer.flush()

if __name__=='__main__': main()
