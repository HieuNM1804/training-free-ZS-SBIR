from .role_b1trace import io,nt,t,np,wb,pv,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();B=k=='B';t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src]
    if B:m=pv.rebuild(*c['W'])
    def encode(side,j):
        tag='g' if side else 'q'
        path=io.META/('trace601_'+tag+'.pt')
        raw=t.load(path,weights_only=True,mmap=True,map_location='cpu')
        x=t.cat([normalize(v.ln_post(a.cuda())@v.proj,dim=1) for a in raw[:,23+j].split(64)])
        if j:assert t.equal(x,c[tag].cuda())
        if B:return x if side else pv.query(m,x,601,30.)
        return (100*(x@c['N'][side].cuda().T)).softmax(1)
    rows=[]
    for i in (0,1):
        X=encode(0,i)
        for j in (0,1):
            G=encode(1,j);z=[]
            for a,x in enumerate(X.split(64)):
                h=slice(a*64,a*64+len(x));s=(x@G.T).cpu()
                v0=metric.evaluate.batched_metrics(s,y[h],g,0,100)
                yes=g==y[h,None];pos=s.gather(1,src[h,None]);good=((pos>s).double()+.5*(pos==s))*yes
                u=(good.sum(1)-.5)/(yes.sum(1)-1)
                z.append(t.cat((v0,u[:,None]),1))
            rows.append(t.cat(z).numpy());print(i,j,rows[-1].mean(0),flush=True);del G
        del X
    np.testing.assert_array_equal(rows[-1][:,:2],r[k][:,:2])
    tag='role_'+k.lower()+'rankmap'
    np.savez_compressed(io.OUT/(tag+'.npz'),a=rows,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
