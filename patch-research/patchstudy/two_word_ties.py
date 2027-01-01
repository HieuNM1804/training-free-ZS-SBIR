"""Both lexicographic keys must be sorted after the tie permutation."""
from two_word import init,save,load_words,local,build,paths,post,measure,assess,t,np


def lex(first,second):
    sec=second.argsort(dim=1,descending=True,stable=True)
    order=sec.gather(1,first.gather(1,sec).argsort(dim=1,descending=True,stable=True))
    return t.empty_like(order).scatter_(1,order,-t.arange(len(order[0]),device=order.device)[None].expand_as(order))


@t.inference_mode()
def run(j):
    V,m,_,G,Q,B,T=load_words(j)
    p,M=local(G,T)
    codes,details=build(p,M)
    del p
    M.square_()
    M.div_(M.sum(1,keepdim=True))
    idx=codes['test']
    strength=M.amax(1).half().float()
    perm=[t.tensor(np.random.default_rng(s).permutation(len(G)),device=G.device) for s in (42,43)]
    _,_,gl,_,Y=paths('sketchy_'+j)
    gl=gl.cuda()
    rows={}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        q=post(Q[sl],T)
        for n,pi in enumerate(perm):
            a=q[:,idx[pi,0]]
            b=q[:,idx[pi,1]]
            def add(k,s):
                rows.setdefault(k+('_43' if n else ''),[]).append(measure(s,gl[pi],Y[sl].cuda(),j).cpu())
            add('test',a+b)
            add('weighted',a*strength[pi])
            add('first',a)
            for name in ['test','sham','top','own','min']:
                s=lex(a,q[:,codes[name][pi,1]])
                add('lex_'+name,s)
                if not i:
                    for r in range(3):
                        order=np.lexsort((-q[r,codes[name][pi,1]].cpu().numpy(),-a[r].cpu().numpy()))
                        assert np.array_equal(s[r].argsort(descending=True).cpu().numpy(),order)
    d=assess(rows,Y,'lex_test')
    d.update(details,device=t.cuda.get_device_name())
    print(j, {k:round(v[0],3) for k,v in d['metrics'].items()})
    save('two_word_ties',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
