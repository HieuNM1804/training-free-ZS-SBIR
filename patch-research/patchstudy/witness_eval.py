"""Measure the locked selected sets. No retrieval labels in discovery."""
from self_naming import evaluate,report
from lexical_transfer import make
from two_word import post,init,save,paths,measure,np,t,load_words,assess
from pathlib import Path
import json,hashlib


def order(x,T,info):
    assert not info['ambiguous'] and info['lower']>info['upper']+1e-10
    p,M,_=make(x,T)
    choices={k:t.tensor(info[k],device=x.device) for k in ('chosen','plain','old')}
    choices['freq']=M.mean(0).argsort(descending=True,stable=True)[:64]
    choices['raw']=p.mean(0).argsort(descending=True,stable=True)[:64]
    assert all(len(u.unique())==64 for u in choices.values())
    return M,choices


def summarize(r,names,Y):
    return report(r,names,Y,'chosen',('fp','p376','qg','old','plain','freq','raw'))


@t.inference_mode()
def run(j):
    f=Path('witness_solve_'+j+'.json')
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest in Path('witness_solve.log').read_text()
    data=json.loads(f.read_bytes())['index']
    V,m,A,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,G,Q,B,T,Y,gl.cuda())
    x=order(G,T,data[0])
    r,c=evaluate(*args,t.arange(len(G),device=G.device),x,x)
    out=dict(whole=summarize(r,names,Y),coverage=[c],source=digest)
    del x
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    half=[order(G[h],T,data[i+1]) for i,h in enumerate(halves)]
    rows=[]
    for i in range(2):
        r,c=evaluate(*args,halves[i],half[1-i],half[i])
        out['coverage'].append(c)
        rows.append(r)
    out.update(transfer=summarize({k:(a+rows[1][k])/2 for k,a in rows[0].items()},names,Y),
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    out['common']={k:int(t.isin(half[0][1][k],half[1][1][k]).sum()) for k in half[0][1]}
    save('witness_eval',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
