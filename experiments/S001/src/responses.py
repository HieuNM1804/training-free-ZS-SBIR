"""Independent per-photo response to a 1/8-area local cover and a dispersed cover."""
from gallery import *
from counter import batches
from pairmetrics import readfeat
@t.inference_mode()
def run(split):
    v=load();names,g,y,q,x=paths(split);buf=np.load('tmp_images.npy',mmap_mode='c');mu,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (data.CLIP_MEAN,data.CLIP_STD)]
    bank=readfeat('p_fp');base=readfeat('q_fp');si=np.load('asym-meta.npz')['indices'];t0=time.monotonic();out=[]
    for raw,checks in batches(Images([q[i] for i in si]),workers=3,n=4):
        a=t.from_numpy(raw.reshape(-1,224,224,3));out.append(t.cat([device(v,b) for b in a.split(96)]).view(len(raw),33,-1).cpu().numpy())
    u=np.concatenate(out);err=(base[si]-t.tensor(u[:,0],device='cuda')).abs().max().item();assert err<1.e-4
    np.save('q_response.npy',u);log('queries',len(si),err,time.monotonic()-t0)
    def masks():
        ar=t.arange(224,device='cuda');yy,xx=t.meshgrid(ar,ar,indexing='ij');ms=[]
        for k in range(2):
            row=yy if k==0 else xx;col=xx if k==0 else yy
            ms.append((row//112)*4+col//56)
        ms.append((yy%4)*2+xx%2)
        return t.stack(ms)[:,None].eq(t.arange(8,device='cuda')[:,None,None]).flatten(0,1)[:,None]
    grid=masks(); assert (grid.sum((1,2,3))==6272).all();log('masks',grid.shape)
    # First tiling and periodic control for all photos. Transpose reserved.
    grid=t.cat((grid[:8],grid[16:]));res=np.lib.format.open_memmap('p_response.npy',mode='w+',shape=(len(buf),16,512),dtype='float32');t1=time.monotonic()
    for i in range(0,len(buf),32):
        a=t.from_numpy(buf[i:i+32]).to('cuda').permute(0,3,1,2).contiguous().float()/255
        a=(a-mu)/sd; b=a[:,None].masked_fill(grid,0).flatten(0,1)
        res[i:i+len(a)]=t.cat([encode(v,j)[1] for j in b.split(128)]).view(len(a),16,512).cpu().numpy()
        if (i+32)%1024==0:res.flush();log('photos',i+32,len(buf))
    res.flush();log('done',len(res),time.monotonic()-t1,t.cuda.max_memory_allocated());Path('responses.done').touch()
if __name__=='__main__':run(sys.argv[1])
