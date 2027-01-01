"""Evaluate arrangement removal globally and within matched score controls."""
from direct_core import features,labels,post,evaluate,init,save,t,np,verified
from direct_word_matches import pairs,study
from second_order import compare
from pathlib import Path
import torch.nn.functional as fn
import time


def codes(X):
    a,b,c,d=X.double().unbind(1)
    a=fn.normalize(a)
    I=a-b-c+d
    rest=a-I
    reflected=2*(a*I).sum(1,keepdim=True)*a-I
    assert (I.norm(dim=1)-reflected.norm(dim=1)).abs().max()<1e-10
    assert ((a*I).sum(1)-(a*reflected).sum(1)).abs().max()<1e-10
    return dict(base=a,detail=b,position=c,neither=d,interaction=I,unit=fn.normalize(I),
                rest=rest,normalized=fn.normalize(rest),reflected=a-reflected)


def gather(s,ix):
    return s[t.arange(len(ix),device=s.device)[:,None,None,None],ix[:,:,:,:2]]


def matched(x,y,ix,term):
    r=ix[:,:,:,:2].reshape(-1)
    same=[]
    for i in range(0,len(r),512):
        q=t.arange(i,i+len(r[i:i+512]),device=x.device)//32
        a=(x[q]*y[term[r[i:i+512]]]).argmax(1)
        same.append(a)
    return t.cat(same).reshape(*ix.shape[:3],2)


@t.inference_mode()
def run(j):
    f=Path('arrange'+j+'.npy')
    for _ in range(360):
        s=Path('arrange_encode.log').read_text()
        if j+' arrangement ' in s:break
        if 'Traceback' in s:raise RuntimeError(s[-500:])
        time.sleep(2)
    digest=verified((f,'arrange_encode'))
    F,H,Q,B,U,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    X=t.tensor(np.load(f),device='cuda')
    A=codes(X)
    assert (A['base']-Q).abs().max()<2e-4
    T=U.double()
    P=post(B.double(),T)
    rows={}
    chunks=[]
    diffs=[]
    hold=[]
    fields=['interaction','angle','remove_detail','remove_position','unit_I','fp','normalized_I','both']
    for start in range(0,len(Y),384):
        sl=slice(start,start+384)
        x=post(A['base'][sl],T)
        orig=x@P.T
        ix=pairs(orig[:,pi],L,Y[sl])
        chunks.append(ix)
        w=matched(x,P,ix,pi)
        def record(key,a):
            s=a[:,pi]
            rows.setdefault(key,[]).append(evaluate(s,L,Y[sl],j).cpu())
            return gather(s,ix).log()
        fp=(F[sl]@H.T)[:,pi]
        rows.setdefault('fp',[]).append(evaluate(fp,L,Y[sl],j).cpu())
        Z={'fp':gather(fp,ix).double()}
        for k,v in A.items():
            Z[k]=record(k,orig if k=='base' else post(v[sl],T)@P.T)
        b=Z['base']
        contrasts=[b-Z['rest'],b-Z['reflected'],b-Z['position'],b-Z['detail'],
                   Z['unit'],Z['fp'],b-Z['normalized'],b-Z['neither'],w,b]
        D=t.stack(contrasts,-1)
        diffs.append(D[:,:,:,0]-D[:,:,:,1])
        hold.append(b[:,:,:,0]-b[:,:,:,1])
    y=Y.cpu().numpy()
    arr={k:t.cat(x).cpu().double().numpy() for k,x in rows.items()}
    out=compare(arr,y,'base')
    import direct_word_matches as dm
    dm.KEYS=fields
    m=study(t.cat(chunks).cpu().numpy(),t.cat(diffs).cpu().numpy(),t.cat(hold).cpu().numpy(),y)
    for z in m.values():del z['contrast']
    out.update(matched=m,norms={k:float(x.norm(dim=1).mean()) for k,x in A.items()},
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),sha=digest)
    assert abs(out['metrics']['base'][0]-[76.442,75.322][int(j)-1])<.005
    print(j,{k:round(v[0],3) for k,v in out['metrics'].items()})
    print(j,m['first_same_near']['metrics'])
    save('arrange_grade',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
