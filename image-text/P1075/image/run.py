from pathlib import Path as P
import sys,os,time,json,hashlib,re
root=P(__file__).resolve().parent
sys.path[:0]=[str(root/'audit'),str(root)]
from guard import deny_ipc
import ctypes as c, socket, errno
# Allow CUDA local driver IPC at startup. Refuse creation of IP sockets in parent and children.
def offline():
    sec=c.CDLL('libseccomp.so.2');sec.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(sec.seccomp_init(0x7fff0000));assert ctx
    class Cmp(c.Structure):
        _fields_=[('arg',c.c_uint),('op',c.c_uint),('a',c.c_uint64),('b',c.c_uint64)]
    for domain in (socket.AF_INET,socket.AF_INET6):
        assert sec.seccomp_rule_add_array(ctx,0x50000|errno.EACCES,sec.seccomp_syscall_resolve_name(b'socket'),1,c.byref(Cmp(0,4,domain,0)))==0
    assert sec.seccomp_load(ctx)==0
    sec.seccomp_release(ctx)
    for domain in (socket.AF_INET,socket.AF_INET6):
        try:socket.socket(domain)
        except PermissionError:continue
        raise RuntimeError('offline restriction not applied')
    return ['AF_INET','AF_INET6']
blocked_net=offline()
from launch import manifest,stage,launch,SHA
from experiments.one_sketch import evaluate as e
from experiments.one_sketch.strict86 import measure
import probe as audit
np,t=e.np,e.torch
t.set_num_threads(1)
part=int(sys.argv[1]); assert part in (1,2)
out=root.parent/f'split{part}'
out.mkdir()
lock=json.loads((root/'lock92.json').read_bytes());assert manifest(root)==lock
names=sorted(e.data.UNSEEN_CLASSES[f'sketchy_{part}'])
photos,queries=[sorted(map(P,e.data.collect_paths(e.INPUT,names,k)[0])) for k in ('photo','sketch')]
assert (len(names),len(photos),len(queries))==[(25,17100,14179),(21,12552,12694)][part-1]
if part==1: assert (photos,queries)==e.ext1_paths(names,True)
ids=lambda ps:[p.relative_to(e.INPUT).as_posix() for p in ps]
rng=np.random.default_rng(42)
pilot=json.loads((root/f'pilot{part}.json').read_bytes())
selected=np.array(pilot['selected'])
assert len(selected)==12*len(names) and len(np.unique(selected))==len(selected)
phmap={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
assert len(phmap)==len(photos)
info=dict(names=names,nphoto=len(photos),nquery=len(queries),seed=42,selected=selected.tolist(),denied=blocked_net,torch=t.__version__,numpy=np.__version__,ids_sha=[e.digest('\n'.join(ids(ls)).encode()) for ls in (photos,queries)],config=e.digest((root/'lock92.json').read_bytes()))
assert pilot['ids_sha']==info['ids_sha']
e.save(out/'check.json',info)
print('coverage',part,len(selected),flush=True)
proof=out/'proof';proof.mkdir()
if part==2:
    e.ext1_paths=lambda n,full:(photos,queries)
    e.COVERAGE={'sketch':12694,'photo':12552}
audit.run(root,lock,proof)
print('audit ok',flush=True)

from experiments.one_sketch.path_pairs import source_scores
from collections import defaultdict
from importlib.metadata import version
from diagnostics1075 import pairs, STUDY
rec=defaultdict(list)
start=time.monotonic()
blocked=[e.INPUT/'sketch',e.INPUT,out/'check.json',root/'tf_sbir/data.py',root/'run.py']
modes=stage(root,out/'code',lock)
assert modes[5:8]==['SR','IR','B']
n=len(photos);m=len(modes)
with (out/'worker.stderr').open('xb') as err, launch(out/'code',out/'tmp',err,blocked) as (w,guard):
    ready,gh=e.index(w,photos)
    assert gh==pilot['rgb']
    assert ready['modes']==modes and ready['checkpoint']==SHA
    e.save(out/'index.json',dict(ready=ready,rgb=gh,guard=guard,torchmetrics=version('torchmetrics'),fields=e.FIELDS))
    print('index ready',gh,ready['seconds'],flush=True)
    gallery=t.tensor([names.index(p.parent.name) for p in photos])
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    device='cuda' if t.cuda.is_available() else 'cpu'
    def finish(qi,scores,dt,bound,src):
        label=names.index(queries[qi].parent.name)
        result=e.evaluate(scores,label,gallery)
        rows=scores[[17,*STUDY]]
        pred=((rows+1)*.5).clamp(t.finfo(rows.dtype).eps,1.)
        orders=pred.topk(n,sorted=True).indices.numpy()
        top=pred.topk(200,sorted=True).indices.numpy()
        rel=gallery.numpy()==label
        assert rel[src]
        same=scores[32].numpy()>0.5
        order=orders[1] if part==1 else top[1]
        hit=rel[order];group=same[order];slots=np.flatnonzero(group)
        H=hit.sum();r=np.arange(len(order))+1
        def ap(v):return (v.cumsum()[v]/r[v]).sum()/max(1,v.sum())
        ref=ap(hit);assert abs(ref-result[25,2*part-2])<2e-6
        cost=(group&~hit).cumsum()/(r*max(1,H))
        debt=cost[group&hit].sum();best=ref
        for k in range(max(0,int((rel&same).sum())-int(same.sum()-len(slots))),min(int((rel&same).sum()),len(slots))+1):
            h=hit.copy();h[slots]=False;h[slots[:k]]=True
            best=max(best,ap(h))
        a=np.flatnonzero(rel&same&(np.arange(n)!=src));c=np.flatnonzero(~rel&same)
        def auc(j):
            if len(a)*len(c)==0:return -1.
            v=scores[j].numpy();neg=np.sort(v[c]);return float(sum(np.searchsorted(neg,v[a],side=side).mean() for side in ('left','right'))/(2*len(neg)))
        collisions=[ref,best,debt,len(a),len(c),H,*[auc(j)for j in (25,1,27,28,29)]]
        source=source_scores(rows.numpy(),pred.numpy(),orders,rel,src)
        credit=source[:,8]+(source[:,1]/source[:,0])/rel.sum()
        assert abs(credit-result[[17,*STUDY],0]).max()<2e-6
        return dict(index=qi,label=label,src=src,source=source[:,[0,8]],top=top.astype(np.uint16),hits=rel[top],
           score_sha=e.digest(scores[:25].numpy().tobytes()),full_sha=e.digest(scores.numpy().tobytes()),dt=dt,collisions=collisions,pairs=bound,metrics=result)
    def commit(j,row):
        for key,val in row.items():rec[key].append(val)
        if (j+1)%60==0 or j+1==len(selected):
            q=out/f'{j+1:05d}.npz'
            np.savez_compressed(q,**rec,modes=modes)
            e.save(q.with_suffix('.json'),dict(sha=e.digest(q.read_bytes()),n=j+1,seconds=time.monotonic()-start))
            print('sealed',j+1,device,round(time.monotonic()-start,2),flush=True)
    todo=deque()
    def collect():
        j,task=todo.popleft();commit(j,task.result())
    with ThreadPoolExecutor(max_workers=2) as cpu:
        for j,qi in enumerate(selected):
            scores,dt=e.request(w,queries[qi],(m,n))
            kd=((scores+1)*.5).clamp(t.finfo(t.float32).eps,1.)
            rel=gallery.numpy()==names.index(queries[qi].parent.name)
            pos=np.flatnonzero(rel);neg=np.flatnonzero(~rel)
            path=queries[qi]
            src=phmap[path.parent.name,re.sub(r'-[0-9]+$','',path.stem)]
            cap=pairs(scores,pos,neg,src)
            if len(todo)==2:collect()
            todo.append((j,cpu.submit(finish,qi,scores,dt,cap,src)))
        while todo:collect()
    w.stdin.close(); assert w.wait(timeout=40)==0
e.save(out/'done.json',dict(n=len(selected),seconds=time.monotonic()-start,mean=t.tensor(np.array(rec['metrics'])).mean(0).tolist(),config=info['config']))
print('complete',flush=True)
