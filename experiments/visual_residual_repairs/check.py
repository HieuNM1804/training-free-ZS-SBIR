"""P218. Lower bounds using baseline photo ranks and paired transitions."""
from pathlib import Path
import hashlib,json,numpy as np
D=Path('ket-qua/anh-anh');P=D/'P218'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())

def load():
    runs=[D/'P208',D/'P209'];v=[read(a/'validation.json') for a in runs]
    assert all(a['baseline_exact'] and a['N']==14179 for a in v)
    rows=[];ids=set()
    for i in range(2):
        fs=[sorted((a/'segments'/str(i)).glob('*.npz'))for a in runs]
        assert all(len(z)==len(x['shards'][i]['segments'])==71 for z,x in zip(fs,v))
        for idx,files in enumerate(zip(*fs)):
            meta=[read(f.with_suffix('.json'))for f in files];base=meta[0]
            for f,m,x in zip(files,meta,v):
                assert sha(f)==m['sha']==x['shards'][i]['segments'][idx]
                assert all(m[k]==base[k] for k in ['query_sha','gallery_sha','classes','start','stop','pair_fields'])
                assert m['modes'][8]=='Best202'
            with np.load(files[0])as a,np.load(files[1])as c:
                for k in ['sketches','class_ids']:np.testing.assert_array_equal(a[k],c[k])
                ids.update(a['sketches'])
                for k in ['ap_all','ap200','p100','hits200']:
                    np.testing.assert_array_equal(a[k][:,:9],c[k][:,:9])
                def pair(z,k,j):return [a,c][z]['pair_changes'][:,meta[z]['pairs'].index([k,j])]
                for j in (0,1):np.testing.assert_array_equal(pair(0,8,j),pair(1,8,j))
                rows.append((a['class_ids'],pair(0,base['modes'].index('ProfileP'),8),pair(1,meta[1]['modes'].index('Center'),8)))
    y,A,C=map(np.concatenate,zip(*rows));assert len(y)==len(ids)==14179
    for a,p,k in zip([A,C],runs,['ProfileP','Center']):
        b=read(p/'paired.json')[k+'-Best202']['transitions']
        assert a.sum(0).tolist()==[b[f]for f in base['pair_fields']]
    return y,A,C

def bins(x):
    a,b,c,d,e,f,g,h,i,j=x.T
    out=[np.stack(z,1)for z in [(a-c,c-g,g),(b-d,d-h,h),(e-i,i)]]
    for z,total in zip(out,(a,b,e)):assert np.min(z)>=0 and np.array_equal(z.sum(1),total)
    return out

def check():
    y,A,C=load();W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
    def ratio(d,m):
        a,b=np.stack([np.bincount(y,weights=t) for t in [d,m]])
        assert len(b)==25 and b.min()>0 and np.all(a>=0) and np.all(a<=b)
        return np.r_[a.sum()/b.sum(),a/b,(W@a)/(W@b)]
    def record(x,h):
        lo,hi=np.quantile(x[26:],[.025,.975]);k=int((x[1:26]>h).sum())
        return dict(point=x[0],ci95=[lo,hi],above=k,threshold=h,passed=bool(lo>h and k>=17))
    out=dict(plan=sha(P/'plan.md'),code=sha(Path(__file__)),validations=[sha(D/q/'validation.json') for q in ('P208','P209')])
    for key,a,c in zip(['fix','harm','entered'],bins(A),bins(C)):
        d=np.maximum(a-c,0);m=a.sum(1);s=d.sum(1)
        assert np.all(s>=np.maximum(m-c.sum(1),0))
        j=out[key]=dict(only_at_least=int(s.sum()),total=int(m.sum()),by_rank=d.sum(0).tolist(),profile=a.sum(0).tolist(),center=c.sum(0).tolist(),coarse=int(np.maximum(m-c.sum(1),0).sum()))
        if key=='fix':
            out['H1']=record(ratio(s,m),1/3);x=ratio(d[:,2],a[:,2]);z=ratio(d[:,:2].sum(1),a[:,:2].sum(1));j.update(deep=x[0],early=z[0]);out['H2']=record(x-z,0)
        elif key=='entered':out['H3']=record(ratio(s,m),.5)
    print(json.dumps(out,indent=1));f=P/'decision.json';data=(json.dumps(out,indent=2,allow_nan=False)+'\n').encode()
    if f.exists():assert f.read_bytes()==data
    else:f.write_bytes(data)

if __name__=='__main__':check()
