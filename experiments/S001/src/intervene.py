"""Each photo is processed independently. Region masks are proxies, not ground truth."""
from common import *
import torch.nn.functional as F

@t.inference_mode()
def main(split):
    while not Path('base.json').is_file(): time.sleep(2)
    v=load(); mu,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (data.CLIP_MEAN,data.CLIP_STD)]
    buf=np.load('tmp_images.npy',mmap_mode='c'); n=len(buf); p=t.tensor(np.load('p_fp.npy'),device='cuda')
    save={}; records=[]; cache={}
    def get(m,inputs):cache['z']=inputs[0][1:].transpose(0,1).clone()
    hook=v.transformer.resblocks[9].attn.register_forward_pre_hook(get)
    axis=t.linspace(-1,1,7,device='cuda'); d=(axis[:,None]**2+axis[None,:]**2).flatten()
    for i in range(0,n,128):
        x=t.from_numpy(buf[i:i+128]).to('cuda').permute(0,3,1,2).contiguous().float()/255
        def fp(u):return encode(v,(u-mu)/sd)[1]
        z0=fp(x);assert (z0-p[i:i+len(x)]).abs().max()<1e-4
        z=F.normalize(cache['z'],dim=-1);b=z[:,d>=1.44]
        bg=((z@b.transpose(1,2)).topk(4,dim=2).values.mean(2))
        def mask(a):
            m=(a.argsort(dim=1,descending=True,stable=True).argsort(1)<24).reshape(-1,1,7,7).float()
            return F.interpolate(m,224,mode='bilinear',align_corners=False)
        w=mask(bg); center=mask(d[None])
        def avg(u):return F.avg_pool2d(u,9,1,4,count_include_pad=False)
        def grey(u):return .299*u[:,0:1]+.587*u[:,1:2]+.114*u[:,2:3]
        def edge(u):
            l=grey(u);return (l[:,:,1:,1:]-l[:,:,:-1,1:]).abs()+(l[:,:,1:,1:]-l[:,:,1:,:-1]).abs()
        y=grey(x);var=(avg(y*y)-avg(y)**2).clamp_min(0);gain=var/(var+.03**2)
        soft=avg(gain)*x+avg((1-gain)*avg(x))
        def atten(m):return x+.75*m*(mu-x)
        e=edge(x);strong=e>.18
        def ratio(a,b):return (a.sum((1,2,3))+1e-7)/(b.sum((1,2,3))+1e-7)
        records.append(t.stack([w.mean((1,2,3)),ratio(edge(soft)*strong,e*strong),ratio(edge(soft)*(~strong),e*(~strong)),ratio((x-y).abs(),x),ratio((x-mu).abs()*w,(x-mu).abs()),ratio((w-center).abs(),w)],1).cpu().numpy())
        for name,u in [('gray',y.expand_as(x)),('soft',soft),('border_sim',atten(w)),('complement',atten(1-w)),('periphery',atten(center)),('rotate',atten(w.flip([2,3])))]:
            feat=fp(u);save.setdefault(name,[]).append(feat)
        if (i+128)%1024==0 or i+128>=n:log('views',min(i+128,n),n)
    hook.remove();np.save('audit.npy',np.vstack(records))
    for name,rows in save.items():
        a=t.cat(rows).cpu().numpy();assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
        np.save('p_'+name+'.npy',a)
    log('done',np.vstack(records).mean(0).tolist(),t.cuda.max_memory_allocated());Path('views.done').touch()
if __name__=='__main__':main(sys.argv[1])

