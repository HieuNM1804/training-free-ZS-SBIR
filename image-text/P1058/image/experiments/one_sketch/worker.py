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
from .visual import VisionTransformer
from tf_sbir.data import CLIP_MEAN, CLIP_STD
import torch.nn.functional as F
MODES=['CLIP','FP','NP','FAR','AR']
CHECKPOINT_SHA='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
def center(x):return x-x.mean(-1,keepdim=True)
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
        self.m=model
        self.norms=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
        chunks=[]
        for start in range(0,count,64):
            n=min(count-start,64)
            raw=receive(PIXELS*n)
            if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
            chunks.append(tuple(x[:n] for x in self.encode(raw)))
        self.gallery=[t.cat(c) for c in zip(*chunks)]
        assert [m.shape[1] for m in self.gallery]==[512]*5
        assert all(t.isfinite(m).all() for m in self.gallery)

    def encode(self,x):
        rgb=x.cuda().permute(0,3,1,2).contiguous().float()/255
        v=self.m
        rgb=(rgb-self.norms[0])/self.norms[1]
        seq=v.conv1(rgb).flatten(2).transpose(1,2)
        content=seq
        seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
        seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
        blocks=v.transformer.resblocks
        assert len(blocks)==12 and seq.shape[0]==197
        query=False
        for i in range(10):
            seq=blocks[i](seq)
            if query:history.append(seq)
            if i==7: e8=seq
            if i==8: e9=seq
        b=blocks[10]
        a=b.attention(b.ln_1(seq))
        prev=seq+a
        update=b.mlp(b.ln_2(prev))
        u=prev+update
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
            return F.linear(x,wv).reshape(n,196,12,64).transpose(1,2)
        def pool(logit,table):
            return (logit.softmax(-1).unsqueeze(-2)@table).squeeze(-2).flatten(-2)
        def message(x):
            return F.normalize((center(F.linear(x,W))*v.ln_post.weight)@v.proj,dim=-1)
        def ar(x):
            return final(u[0]+F.linear(x+bv,W,att.out_proj.bias))
        q=F.linear(norm[0],wq,bq).reshape(n,12,64)
        key=F.linear(z,wk).reshape(n,196,12,64).transpose(1,2)
        natural=(q.unsqueeze(-2)@key.transpose(-1,-2)).squeeze(-2)/8
        base=route(z)
        table=values(z)
        original=pool(natural,table)
        fp=pool(base,table)
        return read(native[0]),message(fp),message(original),ar(fp),ar(original)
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
    ck,=Path('/kaggle/working/clip1058').rglob('ViT-B-16.pt')
    if sha256(ck.read_bytes()).hexdigest()!=CHECKPOINT_SHA: raise ValueError('checkpoint')
    weights={k[7:]:v for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')}
    model=VisionTransformer(224,16,768,12,12,512)
    model.load_state_dict(weights,strict=True)
    del weights
    model=model.float().eval().requires_grad_(False).cuda()

    assert not any(p.requires_grad for p in model.parameters())
    n,=struct.unpack('<I',sys.stdin.buffer.read(4))
    index=Index(model,n)
    dummy=t.ones((1,224,224,3),dtype=t.uint8)
    index.scores(dummy).numpy().tobytes()
    meta=dict(modes=MODES,encoder="visual_only",photos=n,checkpoint=CHECKPOINT_SHA,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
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
