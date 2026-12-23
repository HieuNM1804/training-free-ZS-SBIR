"""Decompose the last visual LN before and after P and through native text heads."""
from .role_bpolar import source,t,np,io,nt,wb,normalize,os,metric,pv,read

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']];D={}
    ln=v.ln_post;A,B=c['W' if k=='B' else 'N'].cuda();src=t.as_tensor(r['s'],dtype=t.long)
    def get(key):
        f=io.META/f'trace601_{key}.pt';D['file'+key]=io.sha(f)
        return t.load(f,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda()
    h=t.cat([get(j) for j in 'qg']);z=t.nn.functional.layer_norm(h,(768,),eps=ln.eps)
    D['err']=float((ln(h)-(z*ln.weight+ln.bias)).abs().max())
    g,b,P=ln.weight.double(),ln.bias.double(),v.proj.double()
    assert (g!=0).all();z=z.double();K=g[:,None]*P;offset=b@P
    ref=(z*g+b)@P
    D['gamma']=g.cpu().numpy();D['tests']=[]
    for d in [1/g,g]:
        R=P/d[:,None];out=(z*(g*d)+b*d)@R;without=(z+b*d)@R
        D['tests'].append([float((out-ref).abs().max()),float((without-ref).abs().max()),float((K-(g*d)[:,None]*R).abs().max()),float((offset-b*d@R).abs().max())])
    def center(x):return x-x.mean(0)
    U=center(A.double()@K.T);V=center(B.double()@K.T)
    D['u']=U.square().sum(0).cpu().numpy();D['v']=V.square().sum(0).cpu().numpy();D['uv']=(U*V).sum(0).cpu().numpy()
    D['n']=len(A);print(D['tests'],g.min(),g.max(),flush=True)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'gauge.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')
