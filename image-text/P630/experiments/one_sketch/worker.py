"""One-way photo ingestion, then one RGB in and one score table out."""
from pathlib import Path
import ctypes as ct
import errno, json, os, struct, sys, time
import torch as t
import tabulate
import numpy as np
import cv2

from torch.nn.functional import normalize
from .visual import VisionTransformer
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from hashlib import sha256
CHECKPOINT_SHA='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
PIXELS = 224 * 224 * 3
from .paths import encode,compare,semantic
MODES=['CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'RFP', 'UFP', 'VisualCross', 'Best202', 'SketchOn', 'PhotoNoL', 'Reverse', 'NativeQOff', 'NativePOff', 'NativeOff', 'TextNative', 'TextQOff', 'TextPOff', 'TextOff', 'VisualPL']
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
        self.visual=model
        self.mean,self.std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
        # Keep photo batch sizes fixed, including a short last batch.
        self.perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
        chunks=[]
        self.qtext,self.ptext=model.text
        self.gallery=t.empty(5,count,((len(self.ptext)+127)//128)*128,device='cuda')
        for i in range(0,count,64):
            n=min(64,count-i)
            raw=receive(PIXELS*n)
            if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
            visual,data=self.encode(self.rgb(raw))
            chunks.append(visual[:n].clone())
            for j in range(0,n,8):
                size=min(n-j,8)
                row=semantic(tuple(x[j:j+8] for x in data),self.ptext,gallery=True)
                self.gallery[:,i+j:i+j+size].copy_(row[:size].transpose(0,1))
        self.features=t.cat(chunks).contiguous()

    def rgb(self,x):
        return x.cuda().permute(0,3,1,2).contiguous().float()/255

    def encode(self,rgb):
        return encode(self.visual,(rgb-self.mean)/self.std,self.perm)

    def scores(self,x):
        if x.shape!=(1,224,224,3) or x.dtype!=t.uint8:
            raise ValueError('exactly one RGB sketch')
        v,q=self.encode(self.rgb(x))
        f=(v[0],semantic(q,self.qtext)[0])
        return self.compare(f).contiguous().cpu()

    def photos(self,x):
        return self.encode(x)

    def compare(self,f):
        return compare((self.features,self.gallery),f)

@t.inference_mode()
def main():
    start=time.monotonic()
    cv2.setNumThreads(1); t.manual_seed(42); t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    if sha256(ck.read_bytes()).hexdigest()!=CHECKPOINT_SHA: raise ValueError('checkpoint')
    from .paths import banks,permutations
    state=t.jit.load(str(ck),map_location='cpu').state_dict()
    text,errors=banks(state)
    print('text padding check',errors,file=sys.stderr,flush=True)
    weights={k[7:]:v for k,v in state.items() if k.startswith('visual.')}
    del state
    model=VisionTransformer(224,32,768,12,12,512)
    model.load_state_dict(weights,strict=True)
    model.text=text
    model.permutations=permutations().cuda()
    del weights
    model=model.float().eval().requires_grad_(False).cuda()
    assert not any(p.requires_grad for p in model.parameters())
    n,=struct.unpack('<I',sys.stdin.buffer.read(4))
    index=Index(model,n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(modes=MODES,encoder="frozen_visual_text",photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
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
