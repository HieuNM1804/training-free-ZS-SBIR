"""Retrospective population decoding from fixed internal reporting channels."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot
BASE=Path('/kaggle/working/clip-rank');OUT=BASE/'internal-report-audit'
from head_contamination import integrated_evidence
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load,visual_populations

def reports(role,ids):
    parts=[torch.load(OUT/f'public-{role}-{h}.pt',weights_only=True) for h in range(4)]
    names=sum([p['names'] for p in parts],[]);order=sorted(range(len(names)),key=names.__getitem__)
    return torch.cat([p['probabilities'] for p in parts])[order][ids].cuda().double()

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.manual_seed(42)
    cats=json.loads((BASE/'classes.json').read_text())[split]
    g,_,gy,gi=load('photo',cats);q,flip,qy,qi=load('sketch',cats)
    gh,qh=reports('photo',gi),reports('sketch',qi)
    draw,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    native_q=((100*(q@draw.T)).softmax(1).double()+(100*(flip@draw.T)).softmax(1).double())/2
    native_g=(100*(g@photo.T)).double().softmax(1)
    native_q_unflipped=(100*(q@draw.T)).softmax(1).double()
    fold=np.array([hashlib.sha256(f'42/gallery-image/{i}'.encode()).digest()[0]&1 for i in gi]);records=[]
    for held in (0,1):
        ref=np.flatnonzero(fold!=held);cols=np.flatnonzero(fold==held)
        _,member=visual_populations(g[ref],128,np.random.SeedSequence([42,128,held]))
        size=member.sum(1);prior=size/size.sum();channels=torch.einsum('zi,ihw->hzw',member,gh[ref])/size[None,:,None]
        theta=(member@native_g[ref])/size[:,None]
        composition=member@one_hot(gy[ref].cuda(),len(cats)).double()/size[:,None]
        for role,observed,native,truth in [('sketch',qh,native_q,qy),('held_photo',gh[cols],native_g[cols],gy[cols])]:
            affinities=torch.einsum('ihw,hzw->ihz',observed,channels).clamp_min(1e-30)
            shuffled=torch.einsum('ihw,hzw->ihz',observed,channels.roll(1,0)).clamp_min(1e-30)
            global_likelihood=(native@theta.T).clamp_min(1e-30).log()
            options={'native':global_likelihood,'heads_matched':affinities.log().sum(1),'heads_scrambled':shuffled.log().sum(1),'native_repeated12':12*global_likelihood,'mean_heads':affinities.mean(1).log()}
            if role=='sketch':options['native_without_flip']=(native_q_unflipped@theta.T).clamp_min(1e-30).log()
            ratio=affinities.log()-(affinities@prior).log()[:,:,None]
            options['contamination_integral']=integrated_evidence(ratio)
            independent=shuffled.log()-(shuffled@prior).log()[:,:,None]
            options['contamination_scrambled']=integrated_evidence(independent)
            common=torch.einsum('ihw,zw->ihz',observed,theta).clamp_min(1e-30)
            common_ratio=common.log()-(common@prior).log()[:,:,None]
            options['common_channel_product']=common.log().sum(1)
            options['common_channel_integral']=integrated_evidence(common_ratio)
            neutral=torch.zeros((3,12,4),device='cuda',dtype=torch.float64)
            assert integrated_evidence(neutral).abs().max()<1e-10
            for name,logp in options.items():
                posterior=(logp+prior.log()).softmax(1);predicted=posterior@composition
                records.append(dict(fold=held,role=role,method=name,accuracy=float(predicted.argmax(1).eq(truth.cuda()).double().mean()*100)))
    report=dict(split=split,diagnostic_only=True,rows=records);(BASE/'head-contamination'/f'common-{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
