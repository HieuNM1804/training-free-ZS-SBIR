"""Extract independent candidate gates in the official gallery order."""
from pathlib import Path
import hashlib,json,torch
from torch.utils.data import DataLoader
from image_data import Images


def extract(reader,P,split,g,coverage):
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy');paths=[]
    for shard in range(4):
        names,_,extra=torch.load(root/f'tu-photo-{shard}.pt',weights_only=True);assert extra is None
        paths.extend(n for n in names if Path(n).parent.name in classes)
    assert len(paths)==len(g)
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['photo']['path_sha256']
    gates=[];error=0.
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        state,_=reader(pixels.cuda());lo=32*i;hi=lo+len(pixels)
        error=max(error,float((state['native']-g[lo:hi]).abs().max()))
        assert error<1e-5,error
        gates.append(state['gate'].clone())
        if i%128==0:print('EXTRACT_GALLERY',split,hi,len(g),flush=True)
    return torch.cat(gates),error,paths
