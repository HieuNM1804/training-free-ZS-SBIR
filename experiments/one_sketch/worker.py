"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
import tabulate
import numpy as np
import cv2
from torch.nn.functional import normalize
from .menu import encode, tables, Q, P, PAIRS
from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, check_file

PIXELS = 224 * 224 * 3
MODES=['CLIP','Z','fixed','mean','select','medoid','sharp','swap','q_only','p_only','match3','mean3','cycle3','logpool','opposite']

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


class Index:
    def __init__(self,model,count):
        self.visual=model.visual
        self.mean,self.std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
        self.features=t.cat([self.encode(receive(PIXELS*min(64,count-i))) for i in range(0,count,64)])
        self.err={}; self.banks=[]; self.photo=[]
        for role,keys in enumerate((Q,P)):
            for key in keys:
                b,err=encode(model,tables(role,key));self.banks.append(b)
                self.err[str(role)+key]=err
                if role:
                    dst=t.empty(count,len(b),device='cuda')
                    for i,x in enumerate(self.features.split(256)):
                        dst[i*256:i*256+len(x)]=(100*(x@b.T)).softmax(-1)
                    self.photo.append(dst)
                print(role,key,err,file=sys.stderr,flush=True)

    def encode(self,x):
        rgb = x.cuda().permute(0,3,1,2).contiguous().float()/255
        return normalize(self.visual((rgb-self.mean)/self.std).float(),dim=1)

    def scores(self, x):
        if x.shape != (1,224,224,3): raise ValueError('exactly one sketch')
        q = self.encode(x)[0]
        log=t.stack([100*(bank@q) for bank in self.banks]);a,b=log.softmax(-1).chunk(2)
        u=a.sqrt();v=b.sqrt();others=(u.sum(0)-u)/3
        i=(u*others).sum(1).argmax();j=(v*others[i]).sum(1).argmax()
        k=(v@v.T).sum(1).argmax();l,m=(log.log_softmax(-1)*log.softmax(-1)).sum(1).view(2,4).argmax(1)
        rows=t.cat([a,log[:4].mean(0).softmax(0)[None]])
        z=t.stack([bank@rows.T for bank in self.photo]).permute(2,0,1)
        g=z[:4];d=t.arange(3,device=q.device);h=g[:3,:3]
        scores=[self.features@q,g[0,0],g[0,2],g.mean((0,1)),g[i,j],g[i,k],g[l,m],g[i,(j+2)%4],g[i].mean(0),g[:,j].mean(0),h[d,d].mean(0),h.mean((0,1)),h[d,(d+1)%3].mean(0),z[4].mean(0),g[i,(v*others[i]).sum(1).argmin()]]
        assert len(scores)==len(MODES)
        return t.stack(scores).contiguous().cpu()

@t.inference_mode()
def main():
    start=time.monotonic()
    t.manual_seed(42); t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    check_file(ck, CHECKPOINT_SHA)
    model=build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    assert not any(p.requires_grad for p in model.parameters())
    n,=struct.unpack('<I',sys.stdin.buffer.read(4))
    index=Index(model,n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(modes=MODES,eot_error=index.err,photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    meta['denied']=restrict()
    print(json.dumps(meta),flush=True)
    while header:=sys.stdin.buffer.read(4):
        size,=struct.unpack('<I',header)
        if size!=PIXELS:
            sys.stdin.buffer.read(size)
            print('REJECT',flush=True)
            continue
        sys.stdout.buffer.write(index.scores(receive(size)).numpy().tobytes())
        sys.stdout.buffer.flush()

if __name__=='__main__': main()
