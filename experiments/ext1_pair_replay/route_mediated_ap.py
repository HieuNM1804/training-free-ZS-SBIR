"""Do opposite logit responses to changing the CLS query cancel out at retrieval time?"""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm,ordered_spatial as os,route_symmetric as rs

def measure(Q,G,g,s):
    y=g[s];gd=g.cuda();rows=[]
    for i in range(0,len(Q),64):
        sl=slice(i,i+64);scores=Q[sl]@G.T
        assert scores.min()>=-1 and scores.max()<1.00001
        low_high=nt.bounds(scores,gd==y[sl,None].cuda())
        val=metric.evaluate.batched_metrics(scores.cpu(),y[sl],g,0,100)
        if i%4096==0:
            a=metric.metrics.evaluate_batch(list(zip(scores.cpu(),y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(val,a,atol=1e-6,rtol=0)
        rows.append(torch.cat([val.double(),low_high.cpu()],1))
    return torch.cat(rows).numpy()

def effects(A,g,s):
    n,d,m,f=A[:,:,0];y=g[s]
    D=.5*((d-n)+(f-m));M=.5*((m-n)+(f-d))
    np.testing.assert_allclose(D+M,f-n,atol=1.e-12,rtol=0)
    def within(keys):
        num=np.bincount(keys,D)*np.bincount(keys,M)
        return (num/np.maximum(1,np.bincount(keys))**2)[keys]
    return os.aggregate(np.stack([D,M,D**2,M**2,D*M,(f-n)**2,within(y),within(s),
        (f-n)>0,(d-f)>0,(d-n)>0,np.abs(D),np.abs(M),np.abs(f-n)],1),y)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta);assert prior['code']==io.sha(rs.__file__)
    idx=io.OUT/'ordered_spatial_queries.npz'
    assert np.load(io.OUT/'ordered_spatial.npz')['queries']==io.sha(idx)
    ref=np.load(idx);V={}
    for k in ('q','g'):
        path=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(path)
        a=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        assert (a[:,0]-c[k]).abs().max()<1.e-6
        V[k]=[c[k].contiguous().cuda()]+[a[:,j].contiguous().cuda() for j in (1,2,3)]
        assert all((v.norm(dim=1)-1).abs().max()<1.e-6 for v in V[k])
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s].numpy()
    out={};mx=np.zeros(2)
    for v in ['v','z']:
        def encode(i):
            a=V['q'][i];b=V['g'][i]
            return (a,b) if v=='v' else (rm.embed(a,T[0],mu,False),rm.embed(b,T[1],mu,False))
        q0,g0=encode(0)
        base=measure(q0,g0,g,s)
        print(v,'NN',base.mean(0),flush=True)
        if v=='z':mx[0]=np.max(abs(base-ref['NN']))
        byrole={r0:[base] for r0 in ('both','q','g')}
        for i in (1,2,3):
            Q,G=encode(i)
            for key,A,B in [('both',Q,G),('q',Q,g0),('g',q0,G)]:
                x=measure(A,B,g,s)
                if key=='both' and v=='z' and i==3:mx[1]=np.max(abs(x-ref['FF']))
                print(v,key,i,x.mean(0),flush=True)
                byrole[key].append(x)
            del Q,G
        del q0,g0
        for key,a in byrole.items():
            A=np.stack(a)
            out[v+key]=np.stack([os.aggregate(x,y) for x in A])
            out[v+key+'e']=effects(A,r['g'],r['s'])
            np.savez_compressed(io.OUT/('route_mediated_ap_'+v+key+'.npz'),x=A)
            out[v+key+'file']=io.sha(io.OUT/('route_mediated_ap_'+v+key+'.npz'))
    assert mx.max()<1.e-6
    np.savez_compressed(io.OUT/'route_mediated_ap.npz',**out,mx=mx,code=io.sha(__file__),
        os=io.sha(os.__file__),rm=io.sha(rm.__file__),rs=io.sha(rs.__file__),nt=io.sha(nt.__file__),
        ev=io.sha(metric.evaluate.__file__),sym=io.sha(meta),ref=io.sha(io.OUT/'native_support.npz'),
        queries=io.sha(idx),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
