import hashlib,torch
from torch.utils.data import DataLoader
from image_data import Images

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def choose(e):
    ids=e['selection']['native_dense_replay']['ids'];truth=e['truth'];paired=e['paired'];rows=[]
    for sid in paired.unique().tolist():
        ix=(paired==sid).nonzero().flatten();t=truth[ix[0]]
        if t<0:continue
        good=ix[ids[ix,0]==t].tolist();bad=ix[ids[ix,0]!=t].tolist()
        if not good or not bad:continue
        key=lambda i:hashlib.sha256(e['paths'][i].encode()).hexdigest()
        rows.append((sid,min(good,key=key),min(bad,key=key)))
    rows.sort(key=lambda row:e['photo_paths'][row[0]])
    assert rows,'No eligible sibling pairs'
    return torch.tensor(rows,dtype=torch.long)

@torch.inference_mode()
def extract(reader,cache,indices):
    selected=set(indices.tolist());records={i:[] for i in range(13)};native=[];paths=[]
    for batch,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
        start=32*batch;take=[j for j in range(len(pixels)) if start+j in selected]
        features,states=reader.extract(pixels.cuda(),torch.tensor(take,dtype=torch.long,device='cuda'))
        assert torch.equal(features.cpu(),cache['native'][start:start+len(pixels)])
        if take:
            for i in records:records[i].append(states[i])
            native.append(features[take].cpu());paths.extend(cache['paths'][start+j] for j in take)
        if batch%16==0:print('ENCODE',start,len(cache['paths']),flush=True)
    reader.close()
    return {i:torch.cat(v,1) for i,v in records.items()},torch.cat(native),paths
