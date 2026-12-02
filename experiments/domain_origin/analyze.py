"""Attribute domain displacement without treating attribution as causation."""
from pathlib import Path
import json
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'domain-origin-v1'


def cosine(a,b):
    return float(normalize(a.double(),dim=-1)@normalize(b.double(),dim=-1))


def geometry(q,g):
    d=q-g;m=d.mean(0)
    return dict(norm=float(m.norm()),mean_class_norm=float(d.norm(dim=-1).mean()),
        coherence=float(m.norm()/d.norm(dim=-1).mean().clamp_min(1e-20)),
        disjoint_fold_cosine=cosine(d[::2].mean(0),d[1::2].mean(0)))


@torch.inference_mode()
def main():
    bank=torch.load(P/'baseline-k8-sum-branch/package/raw-text-bank.pt',weights_only=True)
    text=normalize(bank['source'].double(),dim=-1).mean(0)-normalize(bank['target'].double(),dim=-1).mean(0)
    reports=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q=torch.load(O/(split+'-sketch.pt'),weights_only=True)
        g=torch.load(O/(split+'-photo.pt'),weights_only=True)
        assert q['classes']==g['classes']
        qm,gm=q['means'],g['means'];d=(qm['native']-gm['native']).mean(0)
        components=(qm['components']-gm['components']).mean(0)
        error=float((components.sum(0)-d).abs().max());assert error<3e-6
        contribution=(components@d)/d.square().sum()
        assert abs(float(contribution.sum())-1)<1e-5
        rows=[dict(name=n,projection_share=float(a),norm=float(v.norm()),cosine=cosine(v,d)) for n,a,v in zip(q['component_names'],contribution,components)]
        layers={name:[geometry(qm[name][:,i],gm[name][:,i]) for i in range(qm[name].shape[1])] for name in ['centered','projected']}
        blank=q['blank']['native'].double()
        assert torch.equal(q['blank']['native'],g['blank']['native'])
        anchors=dict(text_prompt_displacement=cosine(d,text),white_minus_black=cosine(d,blank[0]-blank[1]),white_minus_rgbmean=cosine(d,blank[0]-blank[2]),white_direction=cosine(d,blank[0]))
        result=dict(split=split,diagnostic_only=True,full_benchmark=False,classes=len(q['classes']),samples_per_modality=1024,
            native=geometry(qm['native'],gm['native']),component_reconstruction_error=error,components=rows,layers=layers,anchors=anchors,
            interpretation='Exact additive attribution is observational. Fixed blank or prompt alignment does not establish nuisance causality or an eligible retrieval method.')
        (O/(split+'-analysis.json')).write_text(json.dumps(result,indent=2));reports.append(result)
        print('ANALYSIS',split,json.dumps(dict(native=result['native'],anchors=anchors,components=rows)),flush=True)
    (O/'summary.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':main()
