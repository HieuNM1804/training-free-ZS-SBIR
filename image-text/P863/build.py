from pathlib import Path
src=Path('../P861/p862.py').read_text();e=Path('../P630/experiments/one_sketch/abd.py').read_text();e=e[e.index('def encode'):e.index('    return t.stack([route,native')]+'''    return t.stack([route,native,ar(table.mean(2).flatten(-2)),final(u[0]),ar(pool(natural,table.roll(1,2)))],1)
'''
s=src.replace('from experiments.one_sketch.abd import encode','from torch.nn import functional as F\nfrom experiments.one_sketch.paths import center\n'+e)
s=s[:s.index('  q=read(x)')]+'''  feat=read(x)[0];q=feat[1];a=90*(q.repeat(4,1)@T.T);a[3,wid]=90*(q@u);r=a.softmax(1);d=90*(feat[2:]@(u-T[wid]));return t.cat([t.cat([r@G.T,r[:,wid:wid+1]],1)[2:].flatten(),d]).cpu().numpy().tobytes()
'''+s[s.index(' read(t.ones'):]
s=s.replace('ss=[];p=[]','ss=[];p=[];extras=[]').replace("r=np.frombuffer(w.stdout.read(M*(N+1)*4),'<f4').reshape(M,N+1)","raw=np.frombuffer(w.stdout.read((M*(N+1)+3)*4),'<f4');extras.append(raw[-3:]);r=raw[:-3].reshape(M,N+1)").replace('at(d[j])];s=', 'at(d[j]),*[at(d[j]-e) for e in extras[j]]];s=').replace("'p862.npz',grp", "'p863.npz',extra=extras,grp")
compile(s,'p863.py','exec');Path('p863.py').write_text(s)
