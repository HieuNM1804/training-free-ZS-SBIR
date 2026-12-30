from gallery import *
from pathlib import Path
import torch.nn.functional as F

def extract(v,files,role,tag):
    h=hashlib.sha256(); a=[]; b=[];m=0
    if role=='photo': cache=np.lib.format.open_memmap('tmp_images.npy',mode='w+',shape=(len(files),224,224,3),dtype=np.uint8)
    mu,sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
    for raw in data.threaded_batches(Images(files),128,6,True):
        h.update(memoryview(raw.numpy()).cast('B'))
        if role=='photo':cache[m:m+len(raw)]=raw.numpy()
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        native,fp=encode(v,(x-mu)/sd)
        a.append(native);b.append(fp); m+=len(raw)
        if m%2048==0 or m==len(files):log(role,m)
    for label,z in [('clip',a),('fp',b)]:
        y=t.cat(z).cpu().numpy();assert np.isfinite(y).all() and np.allclose(np.linalg.norm(y,axis=1),1,atol=1e-5)
        np.save(tag+'_'+label+'.npy',y)
    return h.hexdigest()

@t.inference_mode()
def start(split):
    v=load();names,g,y,q,x=paths(split);log('paths',len(g),len(q),t.cuda.get_device_name())
    gh=extract(v,g,'photo','p'); assert gh==C['coverage'][split][2]
    qh=extract(v,q,'sketch','q')
    np.savez('eval.npz',pl=y.numpy(),ql=x.numpy(),classes=names,photos=[i.stem for i in g],queries=[i.stem for i in q])
    info=dict(split=split,photo=gh,sketch=qh,device=t.cuda.get_device_name(),torch=t.__version__,metrics=version('torchmetrics'),blocked=offline.blocked_net,clock=time.monotonic()-CLOCK)
    Path('base.json').write_text(json.dumps(info));log('done',info)
if __name__=='__main__':start(sys.argv[1])
