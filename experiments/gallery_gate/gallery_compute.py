"""Stream independent candidates and retain numerical controls."""
import time,torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
from image_data import Images
from gallery_reader import scores,features


def compute(reader,text,gate,white,g,paths):
    out={name:torch.empty(len(text),len(g)) for name in ['sketch_gate_gallery','white_gate_gallery']}
    errors=dict(cache=0.,own_gate=0.,chunk=0.,order=0.)
    start=time.time()
    for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        photo,_=reader(pixels.cuda());lo=batch*32;hi=lo+len(pixels)
        errors['cache']=max(errors['cache'],float((photo['native']-g[lo:hi]).abs().max()))
        assert errors['cache']<1e-5
        white_feature=reader.project(photo['y'],photo['z'],white.expand_as(photo['z']))
        out['white_gate_gallery'][:,lo:hi]=cosine_similarity(text[:,None],white_feature[None],dim=-1).cpu()
        for begin in range(0,len(text),32):
            end=min(begin+32,len(text))
            value=scores(reader,text[begin:end],gate[begin:end],photo)
            out['sketch_gate_gallery'][begin:end,lo:hi]=value.cpu()
            if batch==0 and begin==0:
                first={k:v[:1] for k,v in photo.items()}
                single=scores(reader,text[:1],gate[:1],first)
                errors['chunk']=float((single[0,0]-value[0,0]).abs())
                reverse={k:v.flip(0) for k,v in photo.items()}
                reordered=scores(reader,text[:32].flip(0),gate[:32].flip(0),reverse).flip((0,1))
                errors['order']=float((value-reordered).abs().max())
                own=features(reader,photo['gate'][:1],first)[0,0]
                errors['own_gate']=float((own-photo['native'][0]).abs().max())
                assert max(errors.values())<2e-5,errors
        if batch%128==0:print('GALLERY',hi,len(g),time.time()-start,flush=True)
    return out,errors
