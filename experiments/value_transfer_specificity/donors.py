import hashlib
import torch

def select(paired,siblings):
    labels=paired['labels'];truth=paired['truth'];sources=paired['paired'];paths=paired['paths']
    correct=(paired['selection']['native_dense_replay']['ids'][:,0]==truth)&(truth>=0)
    selected=[];excluded=[]
    for source,good,bad in siblings['pairs'].tolist():
        assert int(sources[bad])==source and int(sources[good])==source
        assert not correct[bad] and correct[good]
        same=(correct&(labels==labels[bad])&(sources!=source)).nonzero().flatten().tolist()
        other=(correct&(labels!=labels[bad])&(truth!=truth[bad])).nonzero().flatten().tolist()
        if not same or not other:
            excluded.append(dict(source=source,bad=bad,missing_same=not same,missing_other=not other));continue
        def path_hash(i):return hashlib.sha256((paths[bad]+'\0'+paths[i]).encode()).hexdigest()
        classes=sorted(set(int(labels[i]) for i in other))
        cls=min(classes,key=lambda c:hashlib.sha256((paths[bad]+'\0class\0'+str(c)).encode()).hexdigest())
        cross=min([i for i in other if int(labels[i])==cls],key=path_hash)
        selected.append([bad,good,min(same,key=path_hash),cross])
    assert selected,'No eligible diagnostic pairs'
    return torch.tensor(selected,dtype=torch.long),excluded
