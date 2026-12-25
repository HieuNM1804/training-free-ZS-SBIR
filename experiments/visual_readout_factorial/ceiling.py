"""Offline diagnostic only. The label-dependent oracle is never a retrieval rule."""
from report import Bootstrap,D,np,read,sha,write

def ceiling():
    data=[]
    for ptr in sorted((D.parent/'P201/segments').glob('*/*.json')):
        rec=read(ptr);file=ptr.with_suffix('.npz');assert sha(file.read_bytes())==rec['sha']
        with np.load(file) as z:
            data.append((z['class_ids'],z['ap_all'].astype(float)*100,z['sketches']))
    y,a,ids=[np.concatenate(x) for x in zip(*data)]
    assert len(ids)==len(np.unique(ids))==14179 and np.unique(y).size==25
    names=rec['modes'];bs=Bootstrap(y);out={}
    assert names[9:13]==['RootFP','UnitFP','RootUnitFP','UnitRootFP']
    for label,pair in [('fixed_unit_photo',[10,11]),('fixed_root_photo',[9,12]),('both_endpoints',[9,10,11,12])]:
        winner=a[:,pair].max(axis=1);base=a[:,11];delta=winner-base
        out[label]=dict(oracle=winner.mean(),reference=base.mean(),choices=[names[j]for j in pair],
             gain=bs.ci(bs.total(delta)),improved=int((delta>0).sum()))
    write('triage.json',out)
    return out
if __name__=='__main__':print(ceiling())
