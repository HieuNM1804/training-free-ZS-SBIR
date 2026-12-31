from common import *

def device(v,raw):
    mu,sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255-mu)/sd)[1]

def paths(split):
    names=sorted(data.UNSEEN_CLASSES[split]);root=Path(os.environ.get('FP_ROOT',INPUT/'sketchy/Sketchy'))
    g,y,gi=collect(root,names,'photo');q,x,qi=collect(root,names,'sketch')
    assert C['counts'][split]==[len(names),len(g),len(q)] and C['coverage'][split][1]==qi
    assert gi==C['coverage'][split][0] or (split=='sketchy_1' and gi==C['alternate_id'])
    return names,g,y,q,x

@t.inference_mode()
def build(split):
    log('loading',split,t.cuda.get_device_name());v=load();names,g,y,q,x=paths(split);log('paths',len(g),len(q))
    h=hashlib.sha256();z=[];m=0
    for raw in data.threaded_batches(Images(g),128,8,True):
        h.update(memoryview(raw.numpy()).cast('B'));z.append(device(v,raw));m+=len(raw)
        if not m%2048 or m==len(g):log('photo',m)
    a=t.cat(z).cpu().numpy();assert h.hexdigest()==C['coverage'][split][2]
    assert a.shape==(len(g),512) and np.allclose(np.linalg.norm(a,axis=-1),1,atol=1e-5)
    f=Path(split+'-fp.npy');np.save(f,a)
    rec=dict(ids=collect(Path(os.environ.get('FP_ROOT',INPUT/'sketchy/Sketchy')),names,'photo')[2],seconds=time.monotonic()-CLOCK,sha=hashlib.sha256(f.read_bytes()).hexdigest(),pixels=h.hexdigest(),peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name(),blocked=offline.blocked_net)
    Path(split+'-fp.json').write_text(json.dumps(rec));log('done',rec)

if __name__=='__main__':build(sys.argv[1])
