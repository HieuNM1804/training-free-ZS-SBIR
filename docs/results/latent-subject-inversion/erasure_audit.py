"""Check whether random patch erasure explains the photo-to-sketch reporting shift."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot
from run import BASE,OUT,load,visual_populations
from latent_subject_inversion import invert_channels

def entropy(x):return -(x*x.clamp_min(1e-20).log()).sum(1).mean()

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((BASE/'classes.json').read_text())[split]
    gallery,_,labels,ids=load('photo',classes);sketch,flip,targets,_=load('sketch',classes)
    draw,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    query=((100*(sketch@draw.T)).softmax(1).double()+(100*(flip@draw.T)).softmax(1).double())/2
    logits=(100*(gallery@photo.T)).double();native=logits.softmax(1)
    parts=[torch.load(OUT/f'erased-photo-{h}.pt',weights_only=True) for h in range(4)]
    names=sum([p['names'] for p in parts],[]);order=sorted(range(len(names)),key=names.__getitem__)
    erased={k:torch.cat([p['probabilities'][k] for p in parts])[order][ids].cuda().double() for k in (12,25,37)}
    folds=np.array([hashlib.sha256(f'42/gallery-image/{i}'.encode()).digest()[0]&1 for i in ids]);rows=[]
    for held in (0,1):
        ref=np.flatnonzero(folds!=held);cols=np.flatnonzero(folds==held)
        _,member=visual_populations(gallery[ref],128,np.random.SeedSequence([42,128,held]))
        sizes=member.sum(1);prior=sizes/sizes.sum()
        composition=member@one_hot(labels[ref].cuda(),len(classes)).double()/sizes[:,None]
        sources={'native':native};temperatures={}
        for keep,prob in erased.items():
            sources[f'erased_{keep}']=prob
            target=entropy(prob[ref]);low,high=.001,100.
            for _ in range(32):
                mid=(low+high)/2
                if entropy((logits[ref]*mid).softmax(1))>target:low=mid
                else:high=mid
            factor=(low+high)/2;sources[f'temperature_{keep}']=(logits*factor).softmax(1);temperatures[str(keep)]=factor
        for name,reading in sources.items():
            channel=member@reading[ref]/sizes[:,None]
            for role,observed,truth in [('sketch',query,targets),('held_photo',native[cols],labels[cols])]:
                states,trace=invert_channels([observed],[channel],prior,(128,))
                agreement=(observed@channel.T)*prior;agreement/=agreement.sum(1,keepdim=True)
                for estimator,mix in [('agreement',agreement),('inverse',states[128])]:
                    predicted=mix@composition
                    kl=(observed*(observed.clamp_min(1e-20).log()-(mix@channel).clamp_min(1e-20).log())).sum(1)
                    rows.append(dict(fold=held,source=name,role=role,estimator=estimator,accuracy=float(predicted.argmax(1).eq(truth.cuda()).double().mean()*100),kl=float(kl.mean()),temperatures=temperatures))
            print(held,name,flush=True)
    (OUT/f'erasure-audit-{split}.json').write_text(json.dumps(dict(split=split,diagnostic_only=True,rows=rows),indent=2))
if __name__=='__main__':main(sys.argv[1])
