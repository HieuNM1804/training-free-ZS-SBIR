from .role_b1trace import io,nt,t,np,wb,pv,normalize,inv,extract
from pathlib import Path
import os
IDS={'B': [-1, -1, 75, 81, 108, -1, 152, 242, 256, 371, 389, -1, 423, 438, 469, 488, 508, 519, 525, 553, 562, -1, 583, -1, -1], 'N': [10192, 1779, 5712, 13905, 1778, 708, 5004, 17635, 2297, 15026, 9110, 1393, 9450, 20055, 14728, 8529, 7559, 3330, -1, 1148, 10670, 8932, 11045, 22238, -1]}
@t.inference_mode()
def run(k):
    reader=wb.setup();v=reader.visual;r,c=nt.cached();B=k=='B';t.set_num_threads(2)
    if B:m=pv.rebuild(*c['W'])
    ids=t.tensor(IDS[k],device='cuda');result={}
    for side,role in enumerate('qg'):
        path=io.META/('trace601_'+role+'.pt')
        if path.exists():h=t.load(path,weights_only=True,mmap=True,map_location='cpu')
        else:
            h=extract(reader,io.paths()[side],c[role])
            if B:t.save(h,path)
        ref=r['g'] if side else r['g'][r['s']];idx=ids[t.as_tensor(ref,device='cuda')]
        if not B:T=c['N'][side].cuda()
        rows=[]
        for j in (22,23,24):
            x=t.cat([normalize(v.ln_post(z.cuda())@v.proj,dim=1) for z in h[:,j].split(64)])
            if j==24:assert t.equal(x,c[role].cuda())
            L=(x.double()@m.output_atoms.T if side else inv.source(m,x)) if B else 100*(x@T.T)
            def rank(b,i):
                z=b.gather(1,i.clamp_min(0)[:,None]);ties=(b==z)&(t.arange(b.size(1),device=b.device)<i[:,None]);return (1+((b>z)|ties).sum(1)).masked_fill(i<0,0)
            rows.append(t.cat([rank(b,i) for b,i in zip(L.split(128),idx.split(128))]).cpu().numpy());del L
        result[role]=np.stack(rows,1)
    name='role_'+k.lower()+'fixedrank'
    np.savez_compressed(io.OUT/(name+'.npz'),**result,ids=IDS[k],dev=os.environ['CUDA_VISIBLE_DEVICES'],code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))
if __name__=='__main__':run('B')
