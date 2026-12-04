"""Localize pair-specific biases in frozen CLIP on the complete KD-SBIR query population."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
PRIMARY = ROOT/'sketch-shape-binding-v1'
UTILITY = ROOT/'shape-lexical-diagnosis-v1'
sys.path.insert(0, str(ROOT/'noun-role-contrast-v1'))
import reference_query as reference
from competition import sketch_logits
from pair_order import evaluate_pairs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(rows, utilities, score):
    left, right = np.triu_indices(8, k=1)
    a, b = rows[:,left], rows[:,right]
    sign = np.where(a < b, 1., -1.)
    key = np.minimum(a,b)*601 + np.maximum(a,b)
    utility_gap = (utilities[:,left]-utilities[:,right])*sign
    unscaled = np.abs(utility_gap)
    total = unscaled.sum(axis=1,keepdims=True)
    weight = unscaled / np.where(total>0,total,1)
    valid = weight > 0
    margin = (score[:,left]-score[:,right])*sign
    return evaluate_pairs(key[valid],margin[valid],utility_gap[valid]>0,weight[valid]), int((total>0).sum())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    official = reference.protocol()
    config = json.loads((reference.B/'config.json').read_text())
    assert all(sha(reference.B/n)==digest for n,digest in config['assets'].items())
    rawbank = torch.load(reference.B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    src, tgt = (normalize(rawbank[k].double(),dim=-1) for k in ('source','target'))
    data = torch.load(reference.B/'constants.pt',weights_only=True,map_location='cuda')
    base = SimpleNamespace(**{k:v.double() for k,v in data.items() if not k.startswith('rotation_')})
    recorded = json.loads((UTILITY/'input-manifest.json').read_text())
    result = {}
    for split in ('sketchy_1','sketchy_2','tuberlin'):
        sketch,gallery,labels,_,coverage=reference.load_split(split)
        del gallery
        report = json.loads((PRIMARY/f'{split}.json').read_text())
        p=PRIMARY/f'{split}-evidence.pt'
        assert sha(p)==report['evidence_sha256'] and report['coverage']==coverage and official==report['protocol']
        prior = torch.load(p,map_location='cpu',weights_only=True)
        ids, all_scores = [], {k:[] for k in ('calibrated','native_sketch_caption','native_photo_caption')}
        for x in sketch.split(128):
            calibrated = sketch_logits(base,x)
            chosen = calibrated.topk(8,dim=-1).indices
            ids.append(chosen.cpu())
            raw = normalize(x.double(),dim=-1)
            scores = {'calibrated': calibrated,'native_sketch_caption':raw @ src.T,'native_photo_caption':raw @ tgt.T}
            for k,v in scores.items():
                all_scores[k].append(v.gather(1,chosen).cpu())
        ids=torch.cat(ids)
        assert ids.equal(prior['ids']) and labels.equal(prior['labels'])
        path=UTILITY/f'{split}-table.pt'
        assert sha(path)==recorded[split]['table']
        u=torch.load(path,map_location='cpu',weights_only=True)['word_class_ap'][labels[:,None],ids].double().numpy()
        outcomes = {}
        for k,v in all_scores.items():
            outcomes[k], usable = compare(ids.numpy(),u,torch.cat(v).numpy())
        assert max(abs(v['query_weight_mass']-usable) for v in outcomes.values())<1e-7
        assert len({v['noun_pairs_with_preference_reversal'] for v in outcomes.values()})==1
        result[split]=dict(query_count=len(sketch),usable_queries=usable,gallery=coverage['photo']['count'],
                           source_SHA=sha(p),utility_SHA=sha(path),diagnostic_only=True,uses_labels=True,
                           protocol=official,full_query_coverage=True,outcomes=outcomes)
        print('ANALYZED',split,usable,flush=True)
    temp=HERE/'measurements.partial'
    temp.write_text(json.dumps(result,indent=2,allow_nan=False))
    temp.replace(HERE/'measurements.json')


if __name__=='__main__':
    main()
