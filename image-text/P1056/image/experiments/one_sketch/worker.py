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
MODES=['CLIP','DINO-S16','DINO-B16','DINOv2-S14','DINOv2-B14']
ROOT=Path('/kaggle/working/dino1056/models')
CK={'v1s': '1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7', 'v2s': 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9', 'v1b': 'bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e', 'v2b': '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'}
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
    from dino_v1 import vit_small,vit_base
    from dinov2.hub.backbones import dinov2_vits14,dinov2_vitb14
    nets=[]
    for tag,fn in zip(('v1s','v1b','v2s','v2b'),(vit_small,vit_base,dinov2_vits14,dinov2_vitb14)):
        p=ROOT/(tag+'.pth'); assert sha256(p.read_bytes()).hexdigest()==CK[tag]
        m=fn(patch_size=16) if tag.startswith('v1') else fn(pretrained=False)
        m.load_state_dict(t.load(p,map_location='cpu',weights_only=True),strict=True)
        nets.append(m.float().eval().requires_grad_(False).cuda())
    return nets

class Index:
    def __init__(self,model,count):
        self.models=[model,*dinoload()]
        assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in self.models)
        self.norms=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD,[.485,.456,.406],[.229,.224,.225])]
        chunks=[]
        for start in range(0,count,64):
            n=min(count-start,64)
            raw=receive(PIXELS*n)
            if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
            chunks.append(tuple(x[:n] for x in self.encode(raw)))
        self.gallery=[t.cat(c) for c in zip(*chunks)]
        assert [m.shape[1] for m in self.gallery]==[512,384,768,384,768]
        assert all(t.isfinite(m).all() for m in self.gallery)

    def encode(self,x):
        rgb=x.cuda().permute(0,3,1,2).contiguous().float()/255
        a,b,c,d=self.norms
        clip=(rgb-a)/b
        dino=(rgb-c)/d
        return [normalize(m(dino if j else clip),dim=-1) for j,m in enumerate(self.models)]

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
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    if sha256(ck.read_bytes()).hexdigest()!=CHECKPOINT_SHA: raise ValueError('checkpoint')
    weights={k[7:]:v for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')}
    model=VisionTransformer(224,32,768,12,12,512)
    model.load_state_dict(weights,strict=True)
    del weights
    model=model.float().eval().requires_grad_(False).cuda()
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
