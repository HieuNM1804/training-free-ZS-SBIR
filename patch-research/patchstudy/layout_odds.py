"""Pair-level log odds at the four combinations of intact and erased layout."""
from direct_core import features,labels,post,evaluate,independent,init,save,t,np,verified
from direct_word_matches import pairs
from arrange_grade import gather,matched
from second_order import compare
from pathlib import Path
import time


def odds(x,y,T):
    u,v=[post(r.double(),T) for r in x.chunk(2,1)]
    p,q=[post(r.double(),T) for r in y.chunk(2,1)]
    return ((u@p.T)*(v@q.T)/((u@q.T)*(v@p.T))).log()


def balance(cases,y):
    ans={}
    cl,ix=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(cl),np.ones(len(cl))/len(cl),10000)
    w=np.vstack([np.ones(len(cl)),w])
    for i,k in enumerate(('first','near200')):
        left,ok,diff,gap,delta=cases[:,i].transpose(2,0,1)
        mask=(ok>0)&(diff!=0)&(gap<=.01)
        n=[]
        z=[]
        for f in [0,1]:
            sel=mask&(left==f)
            vote=(50+50*(2*f-1)*np.sign(delta))*sel
            num=np.bincount(ix,weights=vote.sum(1))
            den=np.bincount(ix,weights=sel.sum(1))
            n.append(int(sel.sum()))
            z.append((w@num)/(w@den))
        score=sum(z)/2
        ans[k]=dict(n=n,correct=[float(score[0]),*np.quantile(score[1:],[.025,.975]).tolist()])
    return ans


@t.inference_mode()
def run(j):
    for _ in range(180):
        s=Path('layout_photo.log').read_text()
        if 'cache '+j+' ' in s:break
        if 'Traceback' in s:raise RuntimeError(s[-550:])
        time.sleep(2)
    f='layout_photo'+j+'.npz'
    g='arrange'+j+'.npy'
    F,H,Q,B,U,V,hashes=features(j)
    hashes[f]=verified((f,'layout_photo'))
    hashes[g]=verified((g,'arrange_encode'))
    T=U.double()
    X=t.tensor(np.load(g)[:,1],device='cuda')
    d=np.load(f)
    G=t.tensor(d['x'],device='cuda')
    W,Z=[post(t.tensor(d[k],device='cuda').double(),T) for k in ('wq','wg')]
    checks=independent(lambda x,y:odds(x,y,T),t.cat([Q,X],1),t.cat([B,G],1))
    assert max(checks['max_abs'])<1e-9
    P=post(B.double(),T)
    R=post(G.double(),T)
    names,L,Y,pi=labels(j)
    rows={}
    hold=[]
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        u=post(Q[sl].double(),T)
        v=post(X[sl].double(),T)
        a=(u@P.T).log()
        b=(u@R.T).log()
        c=(v@P.T).log()
        d=(v@R.T).log()
        change=d-c-b
        score=a+change
        white=a-(u@Z.T).log()-(W@P.T).log()+(W@Z.T).log()
        if not i:
            ref=odds(t.cat([Q[:5],X[:5]],1),t.cat([B[:7],G[:7]],1),T)
            err=float((score[:5,:7]-ref).abs().max())
            assert err<1e-8
        for k,x in dict(fp=F[sl]@H.T,p376=a,no_g=b,no_q=c,neither=d,only_q=a-c,
                        only_g=a-b,drop00=a-c-b,white=white,test=score).items():
            rows.setdefault(k,[]).append(evaluate(x[:,pi],L,Y[sl],j).cpu())
        idx=pairs(a[:,pi],L,Y[sl])
        def diff(x):return x[...,0]-x[...,1]
        w=matched(u,P,idx,pi)
        hold.append(t.stack([idx[...,2],idx[...,3],diff(w),diff(gather(a[:,pi],idx)),
                             diff(gather(change[:,pi],idx))],-1).cpu())
        if i%4608==0:print(j,i)
    y=Y.cpu().numpy()
    arr={k:t.cat(z).double().numpy() for k,z in rows.items()}
    out=compare(arr,y)
    out.update(inputs=hashes,independent=checks,err=err,device=t.cuda.get_device_name(),
               matched=balance(t.cat(hold).numpy(),y),peak=t.cuda.max_memory_allocated())
    print(j,{k:round(v[0],3) for k,v in out['metrics'].items()},out['matched'])
    save('layout_odds',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
