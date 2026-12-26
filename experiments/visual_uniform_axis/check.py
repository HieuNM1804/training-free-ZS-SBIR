"""Use only completed, receipt-verified P209 evaluation records."""
from pathlib import Path
import json,hashlib,re
from preference import analyze,np
D=Path('ket-qua/anh-anh');P=D/'P209';out=D/'P215'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rd=lambda f:json.loads(f.read_bytes())
def main():
    v=rd(P/'validation.json');gate=rd(P/'decision.json')
    assert v['N']==14179 and v['baseline_exact']
    for k in ['P203','P206']:assert max(gate['maximum_absolute_error_'+k].values())==0
    rows=[]
    for sh in v['shards']:
        parts=sorted((P/'segments'/str(sh['shard'])).glob('*.npz'))
        assert sh['exit']==0 and len(parts)==len(sh['segments'])==71
        for f,h in zip(parts,sh['segments']):
            m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h
            j=[m['modes'].index(t) for t in ('Best202','DirectionQ','RadiusQ','SwapQ','Center','CenterQ')]
            with np.load(f,allow_pickle=False)as z:
                a=z['path_data'][:,:,j,:].astype(float)
                M=np.stack([a[:,5,:,0],a[:,7,:,3]],-1)
                W=100*(a[:,7,[0,3],2]-a[:,7,[4,5],2])
                rows.append([z['sketches'],z['class_ids'],M,W])
    names,y,M,W=map(np.concatenate,zip(*rows))
    src,g=np.unique([re.sub(r'-[0-9]+\.png$','',s)for s in names],return_inverse=True)
    assert len(set(names))==len(y)==14179 and len(src)==2500
    assert np.isfinite(M).all() and np.isfinite(W).all()
    t=analyze(names,g.ravel(),y,M,W);assert t['n']==11679 and len(t['groups'])==25
    t.update(columns=['H1_pp','H2_pp','H1_excess_pp','H2_excess_pp','same_sign','swapped_sign'],plan=sha(out/'plan.md'),inputs=sha(P/'validation.json'),scripts={f.name:sha(f)for f in Path(__file__).parent.glob('*.py')})
    b=(json.dumps(t,indent=2,allow_nan=False)+'\n').encode();f=out/'decision.json'
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
    print(t['means'],t['ci'],t['up'],t['passed'])
if __name__=='__main__':main()
