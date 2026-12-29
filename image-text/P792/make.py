from pathlib import Path
s=Path('../P784/p785.py').read_text();m=Path('../P630/experiments/one_sketch/abd.py').read_text();m=m[m.index('def encode('):m.index('    return t.stack([route,native')];s=s.replace('from experiments.one_sketch.abd import encode','from experiments.one_sketch.paths import center\nfrom torch.nn import functional as F')
s=s[:s.index('@t.inference_mode()')]+'''def edges():
    g=t.Generator().manual_seed(42);p=t.arange(49);E=t.tensor([(a,b)for a in range(49)for b in range(a+1,49)if abs(a//7-b//7)+abs(a%7-b%7)==1]).T
    r=(p//7-3)**2+(p%7-3)**2
    for c in r.unique():
        j=t.where(r==c)[0];p[j]=j[t.randperm(len(j),generator=g)]
    assert t.equal(r,r[p]) and t.equal(E.flatten().bincount(),p[E].flatten().bincount())
    return t.cat([E,p[E]],1).cuda()
'''+m+'''    i,j=perm;A=natural[0].softmax(-1).T;V=table[0].transpose(0,1)
    delta=((A[i]-A[j])[:,:,None]*(V[j]-V[i])).flatten(1)
    ref=pool(natural,table);swap=ar(ref+delta)
    J=t.arange(49,device=z.device).expand(4,49).clone();r=t.arange(4,device=z.device);ii=i[::42];jj=j[::42];J[r,ii]=jj;J[r,jj]=ii
    direct=ar((V[J]*A[None,:,:,None]).sum(1).flatten(1))
    return native[0],swap-native,(direct-swap[::42]).abs().max()

'''+s[s.index('@t.inference_mode()'):];s=s.replace(' G=post(P[:,0])',' G=post(P[:,0]);perm=edges()').replace('  q=encode','  q,d,e=encode').replace('/255-mean)/std,None)[0]','/255-mean)/std,perm)').replace('u=post(q[1]);return t.cat([G@u,u])','u=post(q);return t.cat([G@u,u,d.flatten(),e.view(1)])');Path('make.py').write_text('') if False else None
Path('core.txt').write_text(s[:s.index('def diagnose')]);Path('tail.txt').write_text(s[s.index('@t.inference_mode()\ndef evaluate'):])
