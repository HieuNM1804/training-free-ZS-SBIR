from pathlib import Path
import os
from .role_b1trace import io,nt,t,np,wb,pv,normalize,inv
from .role_b1inverse import metric
from .role_bfixedrank import IDS

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();B=k=='B';t.set_num_threads(2)
    g=t.from_numpy(r['g']);y=g[r['s']];q=c['q'].cuda();ids=t.tensor(IDS[k])[y]
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True,map_location='cpu')
    U=t.cat([normalize(v.ln_post(b.cuda())@v.proj,dim=1) for b in h[:,23].split(64)]);V=c['g'].cuda()
    if B:
        m=pv.rebuild(*c['W']);P=inv.source(m,q).softmax(1);a=m.output_atoms
        Q=pv.query(m,q,601,30.);P=P/(P@a).norm(dim=1,keepdim=True)
        R,S=[x.double()@a.T for x in (U,V)]
    else:
        D,T=c['N'].cuda();Q=P=(100*(q@D.T)).softmax(1)
        U,R=[(100*(U@T.T)).softmax(1)]*2;V,S=[(100*(V@T.T)).softmax(1)]*2
    result=[];mins=[]
    for i in range(0,len(q),64):
        sl=slice(i,i+64);j=ids[sl];u=Q[sl];lo=(u@U.T).cpu();hi=(u@V.T).cpu()
        same=g==y[sl,None];idx=j.clamp_min(0).cuda();a=P[sl].gather(1,idx[:,None])
        shift=(a*(S[:,idx].T-R[:,idx].T)).cpu().masked_fill(j[:,None]<0,0)
        cells=(lo,hi,(lo+shift).float(),(hi-shift).float(),t.where(same,hi,lo),t.where(same,lo,hi))
        mins.append([(float(z.min()),float(z.max())) for z in cells]);rows=[]
        for z in cells:rows.append(metric.evaluate.batched_metrics(z,y[sl],g,0,100))
        result.append(t.stack(rows,1))
    A=t.cat(result).numpy();np.testing.assert_array_equal(A[:,1],r[k][:,:2]);print(k,A.astype(float).mean(0))
    tag='role_'+k.lower()+'termshift'
    np.savez_compressed(io.OUT/(tag+'.npz'),a=A,limits=mins,ids=IDS[k],code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())

if __name__=='__main__':run('B')
