"""Audit only. Check all Ext1 byte streams and cached CLS/fixed vectors against raw KD RGB."""
from pathlib import Path
import hashlib
from PIL import Image
from tf_sbir.data import normal_transform
from .radial import io,torch,np,freeze,normalize
from . import native_ties as nt
SRC=Path('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy')
class Original:
    def __init__(self,paths,kind):
        self.paths=paths;self.f=normal_transform(224);first=Path(paths[0]);self.base=SRC/kind
        if not (self.base/first.parent.name/first.name).is_file():
            matches=[a.parents[1] for a in self.base.rglob(first.name) if a.parent.name==first.parent.name]
            assert len(matches)==1,matches
            self.base=matches[0]
        print('base',self.base,flush=True)
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        file=Path(self.paths[i]);src=self.base/file.parent.name/file.name
        assert src.read_bytes()==(io.CACHE/'pixels'/file).read_bytes()
        with Image.open(src) as im:return self.f(im.convert('RGB'))
@torch.inference_mode()
def run():
    io.setup();r,c=nt.cached();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;bank=io.fixed.filters(reader)
    assert io.sha(ck)==r['ck'] and not any(p.requires_grad for p in v.parameters())
    means=torch.tensor(io.CLIP_MEAN)[:,None,None];sd=torch.tensor(io.CLIP_STD)[:,None,None]
    stats=[];bad=[]
    for kind,key,paths in zip(['sketch','photo'],['q','g'],io.paths()):
        nfail=0;A=Original(paths,kind);B=io.Pixels(io.CACHE/'pixels',paths)
        cls=c[key];F=freeze.source(kind)[0]['visual'];n=0;err=torch.zeros(6,device='cuda')
        for a,b in zip(io.threaded_batches(A,64,4,True),io.threaded_batches(B,64,2,True),strict=True):
            t=slice(n,n+len(a));n+=len(a); x=a.cuda(non_blocking=True)
            inp=((b.permute(0,3,1,2).float()/255-means)/sd).cuda()
            z=v.conv1(x).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:z=layer(z)
            pref=io.fixed.read(reader,z[1:],bank)
            out=normalize(v.ln_post(reader.blocks[-1](z)[0])@v.proj)
            nfail+=int(((out-cls[t].cuda()).abs().amax(1)>=1e-5).sum())
            cpu_err=torch.stack([(x-inp).abs().max(),(out-cls[t].cuda()).abs().max(),(pref-F[t].cuda()).abs().max()])
            raw=((a*sd+means)*255).round().to(torch.uint8).contiguous()
            assert torch.equal(raw,b.permute(0,3,1,2))
            z0=raw.cuda().float()/255
            x=(z0-means.cuda())/sd.cuda()
            dx=(x-inp).abs().max()
            z=v.conv1(x).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:z=layer(z)
            pref=io.fixed.read(reader,z[1:],bank)
            out=normalize(v.ln_post(reader.blocks[-1](z)[0])@v.proj)
            err=torch.maximum(err,torch.cat([cpu_err,torch.stack([dx,(out-cls[t].cuda()).abs().max(),(pref-F[t].cuda()).abs().max()])]))
            if n%2048==0 or n==len(paths):print(kind,n,err.tolist(),flush=True)
        assert n==len(paths) and err[0]==0 and err[4:].max()<1e-5,err
        bad.append(nfail)
        stats.append([n,*err.tolist()])
    np.savez_compressed(io.OUT/'role_rgb_exact.npz',bad=bad,x=np.array(stats),code=io.sha(__file__),ck=io.sha(ck),native=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
