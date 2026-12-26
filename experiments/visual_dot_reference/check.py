"""P219. Paired post hoc comparison, using only archived evaluator output."""
from pathlib import Path
import hashlib, json, io, tarfile, ast, base64
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P219';S=D.parent/'side-fp49-b1-z'
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(p.read_bytes())
hashfile=lambda p:sha(p.read_bytes())

def inspect_code():
    report=read(S/'report.json')
    assert hashfile(S/'runtime.tgz')==report['runtime'] and hashfile(S/'paired.tgz')==report['paired']
    with tarfile.open(S/'runtime.tgz') as z:
        get=lambda n:z.extractfile('experiments/one_sketch/'+n).read()
        ids=np.load(io.BytesIO(get('native_ids.npy'))).astype('<i4')
        text=get('text.py').decode();old=get('paths.py').decode();worker=get('worker.py').decode()
    assert len(ids)==len(set(ids))==32875 and '(100*(part@ptext.T)).softmax(-1)' in worker
    assert 'x@(100*(self.qtext@q)).softmax(0)' in worker
    with tarfile.open(D/'P201/visual.tgz') as z:
        path=z.extractfile('image/experiments/one_sketch/paths.py').read().decode()
    constants={n.targets[0].id:ast.literal_eval(n.value)for n in ast.parse(path).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)and n.targets[0].id in ('IDBITS','IDSHA')}
    mask=np.frombuffer(base64.b64decode(constants['IDBITS']),np.uint8)
    np.testing.assert_array_equal(ids,np.flatnonzero(np.unpackbits(mask)))
    assert sha(ids.tobytes())==constants['IDSHA']
    for l in ('49406,320,3610,539,320','49406,320,1125,539,518','269,49407'):
        assert all(l in s.replace(' ','')for s in (path,text))
    for expr in ['ar(fp)','message(fp)','base=route(z)','fp=pool(base,table)','read(native[0])']:
        assert expr in path and expr in old
    assert 'posterior=logits.softmax(-1)' in path and 'F.normalize(posterior,dim=-1)' in path
    return dict(ids=constants['IDSHA'],runtime=report['runtime'],paired=report['paired'])

def load():
    rows=[];seen=set();val=[read(D/t/'validation.json')for t in ['P201','P208']]
    for v,t in zip(val,['P201','P208']):
        assert v['baseline_exact'] and v['N']==14179 and v['bundle']==hashfile(D/t/'visual.tgz')
    for i in range(2):
        a=S/str(i);s=read(a/'summary.json');u=a/'paired.npz'
        assert hashfile(u)==s['paired_sha256'] and hashfile(a/'audit.json')==s['audit_sha256']
        with tarfile.open(S/'paired.tgz')as z:assert z.extractfile(f'{i}/paired.npz').read()==u.read_bytes()
        with np.load(u)as z:
            ids=z['sketches'];y=z['class_ids'];seen.update(ids);classes=list(z['classes'])
            assert sha('\n'.join(ids).encode())==s['query_ids_sha256']
            old=np.stack([z[f]for f in ['AP','AP200','P200']],-1).astype(float)*[100,100,200]
            assert np.max(abs(old[:,:,2].round()-old[:,:,2]))<1e-4
            old[:,:,2]=old[:,:,2].round();a={n:old[:,j]for j,n in enumerate(z['modes'])}
        out={k:a[n]for k,n in zip(['Old','OldR','OldF','Dot','DotR','DotF'],['CLIP','FP_route','FP_vector','Z','Z_route','Z_vector'])}
        for t,v in zip(['P201','P208'],val):
            pieces=[];j0=0
            files=sorted((D/t/'segments'/str(i)).glob('*.npz'))
            assert len(files)==len(v['shards'][i]['segments'])==71
            for j,f in enumerate(files):
                m=read(f.with_suffix('.json'));at=slice(m['start'],m['stop'])
                assert j0==at.start and m['query_sha']==s['query_ids_sha256']
                j0=at.stop
                assert m['classes']==classes and m['gallery_sha']==s['gallery_rgb_sha256']==v['gallery']
                assert hashfile(f)==m['sha']==v['shards'][i]['segments'][j]
                with np.load(f)as z:
                    np.testing.assert_array_equal(z['sketches'],ids[at]);np.testing.assert_array_equal(z['class_ids'],y[at])
                    pieces.append(np.stack([z[k]for k in ['ap_all','ap200','hits200']],-1).astype(float)*[100,100,1])
                if j==0:names=m['modes']
                assert names==m['modes']
            assert j0==len(ids)
            for name,x in zip(names,np.concatenate(pieces).transpose(1,0,2)):
                if name in out:np.testing.assert_array_equal(x,out[name])
                out[name]=x
        rows.append((y,out))
    y=np.concatenate([a[0]for a in rows]);assert len(y)==len(seen)==14179 and len(set(y))==25
    return y,{k:np.concatenate([a[1][k]for a in rows]) for k in out}

def check():
    provenance=inspect_code();y,d=load();n=np.bincount(y);W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
    def stats(z,h=(0,0,0)):
        a=np.stack([np.bincount(y,weights=x)for x in z.T],axis=1)
        v=a/n[:,None];b=(W@a)/(W@n)[:,None];loo=(a.sum(0)-a)/(len(y)-n)[:,None]
        c=np.quantile(b,[.025,.975],axis=0);up=(v>h).sum(0)
        return dict(mean=z.mean(0).tolist(),ci=c.T.tolist(),classes_up=(v>0).sum(0).tolist(),above=up.tolist(),threshold=h,passed=((c[0]>h)&(up>=17)).tolist(),sketch_up=(z>0).sum(0).tolist(),sketch_down=(z<0).sum(0).tolist(),loo=np.array([loo.min(0),loo.max(0)]).T.tolist(),net_hits=int(z[:,2].sum()),max_abs=abs(z).max(0).tolist(),classes=v.tolist())
    out=dict(plan=hashfile(P/'plan.md'),code=hashfile(Path(__file__)),source=provenance,validations=[hashfile(D/t/'validation.json')for t in ('P201','P208')],n=n.tolist(),means={k:x.mean(0).tolist()for k,x in d.items()})
    pairs=[('Old','CLIP'),('OldR','Route'),('OldF','FP'),('DotR','Unit'),('DotF','UnitFP'),('Best202','DotR'),('Best202','Dot'),('ProfileP','Dot'),('ProfileP','DotR'),('DotR','DotF'),('Unit','UnitFP')]
    out['comparisons']={a+'-'+b:stats(d[a]-d[b],(2,0,0)if (a,b)==('ProfileP','DotR')else(0,0,0))for a,b in pairs}
    out['comparisons']['interaction']=stats((d['DotR']-d['Unit'])-(d['DotF']-d['UnitFP']),(2,0,0))
    for k,x in out['comparisons'].items():
        print(k,'mean',np.round(x['mean'],4),'CI',np.round(x['ci'],4).tolist(),'up',x['classes_up'],'above',x['above'],'sketches',x['sketch_up'],x['sketch_down'],'net',x['net_hits'],'loo',np.round(x['loo'][0],3),'max',np.round(x['max_abs'],4))
    f=P/'decision.json';b=(json.dumps(out,indent=1,allow_nan=False)+'\n').encode()
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
if __name__=='__main__':check()
