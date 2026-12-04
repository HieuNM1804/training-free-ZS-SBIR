"""Full official evaluation of sketch-conditioned public retrieval utility."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
SHAPE = ROOT/'sketch-shape-binding-v1'
UTIL = ROOT/'shape-lexical-diagnosis-v1'
PAIR = ROOT/'noun-pair-ambiguity-v1'
sys.path[:0] = [str(ROOT/'noun-role-contrast-v1'), str(PAIR)]
import reference_query as reference
from diagnostics import per_query_metrics
from pair_order import evaluate_pairs
from public_tasks import text_atoms
from selector import choose_queries, frequency_permutation

SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_tensor(value, path):
    temp = path.with_suffix('.partial')
    torch.save(value, temp)
    os.replace(temp, path)


def draw_action(query, atoms, action):
    choose = action.to(query.device)
    return torch.where((choose < 0)[:, None], query, atoms[choose.clamp_min(0)])


def assemble(base, assets, atoms, sketches):
    baseline = reference.query(base, sketches, k=8, beta=30.)
    permutation = frequency_permutation(assets.counts, assets.terms)
    collected = ({}, {}, {})
    errors = {}
    for start in range(0, len(sketches), 48):
        part = slice(start, start + 48)
        actions, scores, extra, checks = choose_queries(base, assets, atoms, sketches[part], baseline[part], permutation)
        for data, group in zip((actions, scores, extra), collected):
            for k,v in data.items():
                group.setdefault(k, []).append(v.cpu())
        for k,v in checks.items():
            errors[k] = max(errors.get(k, 0.), v)
        if start and start % 4800 == 0:
            print('QUERIES_FIXED', start, len(sketches), flush=True)
    actions, scores, extra = ({k:torch.cat(v) for k,v in group.items()} for group in collected)
    return baseline, actions, scores, extra, errors


def paired_ci(difference, labels):
    ids = labels.numpy()
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=difference.double().numpy())
    draws = np.random.default_rng(42).integers(0,len(counts),size=(5000,len(counts)))
    return np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()


def pair_agreement(ids, utility, scores):
    rows = ids.numpy()
    i,j = np.triu_indices(8,k=1)
    a,b = rows[:,i],rows[:,j]
    canonical = np.where(a<b,1.,-1.)
    key = np.minimum(a,b)*601+np.maximum(a,b)
    u = utility.numpy()
    gap = (u[:,i] - u[:,j])*canonical
    weights = np.abs(gap)
    total = weights.sum(1,keepdims=True)
    weights /= np.where(total>0,total,1)
    mask = weights > 0
    results = {}
    for name,v in scores.items():
        raw = v.numpy()
        margin = (raw[:,i]-raw[:,j])*canonical
        results[name] = evaluate_pairs(key[mask], margin[mask], gap[mask]>0, weights[mask])
    return results


def label_diagnosis(split, labels, actual_AP, base_ap, ids, witnesses, assets):
    # This test substitutes the true class for the inferred public task only after all actions are saved.
    classes = json.loads((ROOT/'sketchy/classes.json').read_text())[split]
    words = json.loads((HERE/'inputs/words20k.json').read_text())
    normalize = lambda x: re.sub('[^a-z0-9]', '', x.lower())
    terms = {}
    for i,w in enumerate(assets.terms.cpu().tolist()):
        terms.setdefault(normalize(words[w]), []).append(i)
    lookup = [terms.get(normalize(c), []) for c in classes]
    gold = torch.tensor([v[0] if len(v) == 1 else -1 for v in lookup])[labels]
    mask = gold >= 0
    if not mask.any():
        return {'matched_queries':0, 'matched_classes':0}
    table = assets.singleton_AP.cpu().T
    pred = table[gold[mask]]
    held = ids[mask]
    y = labels[mask]
    global_choice = pred.argmax(1)
    local_choice = held.gather(1,pred.gather(1,held).argmax(1,keepdim=True)).flatten()
    return dict(matched_queries=int(mask.sum()), matched_classes=int(y.unique().numel()),
                known_task_in_inferred_eight=float((witnesses[mask]==gold[mask,None]).any(1).double().mean()),
                best_public_global_word_actual_AP=float(actual_AP[y,global_choice].mean()),
                best_actual_global_word_AP=float(actual_AP[y].amax(1).mean()),
                best_public_local_word_actual_AP=float(actual_AP[y,local_choice].mean()),
                best_actual_local_word_AP=float(actual_AP[y[:,None],held].amax(1).mean()),
                baseline_AP_for_matched=float(base_ap[mask].double().mean()))


@torch.inference_mode()
def evaluate(split, base, assets, anchors, official, construction):
    started = time.monotonic()
    sketches,photos,labels,photo_labels,coverage=reference.load_split(split)
    baseline,choices,scores,extra,checks=assemble(base,assets,anchors,sketches)
    actions_file=HERE/f'{split}-actions.pt'
    save_tensor(dict(choices=choices, scores=scores, diagnostics=extra),actions_file)
    print('ALL_ACTIONS_FIXED',split,sha(actions_file),flush=True)
    # Target class information and the real utility table enter below this boundary.
    prior_report=json.loads((SHAPE/f'{split}.json').read_text())
    assert prior_report['coverage']==coverage and prior_report['protocol']==official
    prior_path=SHAPE/f'{split}-evidence.pt'
    assert sha(prior_path)==prior_report['evidence_sha256']
    previous=torch.load(prior_path,map_location='cpu',weights_only=True)
    ids=extra['ids']
    assert ids.equal(previous['ids']) and labels.equal(previous['labels'])
    tbl=UTIL/f'{split}-table.pt'
    info=json.loads((UTIL/'input-manifest.json').read_text())[split]
    assert sha(tbl)==info['table']
    lexical=torch.load(tbl,map_location='cpu',weights_only=True)
    assert lexical['words']==json.loads((reference.B/'words.json').read_text())
    assert lexical['classes']==json.loads((ROOT/'sketchy/classes.json').read_text())[split]
    ap_table=lexical['word_class_ap'].double()
    p_table=lexical['word_class_precision'].double()
    measure=per_query_metrics()
    direct={}
    for name in ('baseline','full'):
        direct[name]=measure(draw_action(baseline,anchors,choices[name]),photos,labels,photo_labels,split)
        print('KD_FULL',split,name,float(direct[name][0].mean()),float(direct[name][1].mean()),flush=True)
    ap0,pr0,map_k,p_k=direct['baseline']
    assert ap0.equal(previous['aps']['baseline']) and pr0.equal(previous['precisions']['baseline'])
    assert (map_k,p_k)==(prior_report['map_k'],prior_report['p_k'])
    official_ap,official_precision,official_mk,official_pk=reference._retrieval_metrics(
        draw_action(baseline,anchors,choices['full']),photos,labels,photo_labels,split)
    assert (official_mk,official_pk)==(map_k,p_k)
    assert official_ap==direct['full'][0].mean() and official_precision==direct['full'][1].mean()
    checks['original_KD_evaluator_full_primary']=True
    aps, precisions, outcomes={},{},{}
    for name, action in choices.items():
        changed=action>=0
        ap=torch.where(changed,ap_table[labels,action.clamp_min(0)],ap0.double())
        pr=torch.where(changed,p_table[labels,action.clamp_min(0)],pr0.double())
        if name in direct:
            checks[name+'_official_AP']=float((ap-direct[name][0].double()).abs().max())
            checks[name+'_official_P']=float((pr-direct[name][1].double()).abs().max())
            assert max(checks[name+'_official_AP'],checks[name+'_official_P'])<2e-5,checks
            ap,pr=direct[name][0].double(),direct[name][1].double()
        # Each control reuses actual KD singleton rankings. Probe switched and retained cases.
        idx=torch.cat((changed.nonzero().flatten()[:12], (~changed).nonzero().flatten()[:4])).unique()
        spot=measure(draw_action(baseline[idx],anchors,action[idx]),photos,labels[idx],photo_labels,split)
        err=max(float((spot[0].double()-ap[idx]).abs().max()),float((spot[1].double()-pr[idx]).abs().max()))
        assert err<2e-5,(name,err)
        delta=ap-ap0.double()
        inside=(ids==action[:,None]).any(1)
        aps[name],precisions[name]=ap,pr
        outcomes[name]=dict(mAP=float(ap.mean()),precision=float(pr.mean()),delta_mAP=float(delta.mean()),
            switched=int(changed.sum()),outside_eight=int((changed & ~inside).sum()),
            improved=int((delta>0).sum()),degraded=int((delta<0).sum()),
            switched_mean_delta=float(delta[changed].mean()) if changed.any() else None,
            official_spot_max_error=err)
    assert scores['proxy'].shape==ids.shape
    utility=ap_table[labels[:,None],ids]
    family=torch.cat((ap0.double()[:,None],utility),dim=1)
    optimistic=family.masked_fill(~extra['pareto_possible'],-torch.inf).amax(1)
    winners=extra['witness_winners']
    reach=torch.where(winners>=0,ap_table[labels[:,None],winners.clamp_min(0)],ap0.double()[:,None]).amax(1)
    limited=torch.stack((reach,ap0.double(),aps['full'],aps['expected_only'])).amax(0)
    pair=pair_agreement(ids,utility,scores)
    saved_pair=json.loads((PAIR/'measurements.json').read_text())[split]['outcomes']['calibrated']
    assert abs(saved_pair['observed_sign_agreement']-pair['calibrated']['observed_sign_agreement'])<1e-10
    actual_gate=all(outcomes['full']['mAP']>outcomes[n]['mAP'] for n in ('baseline','reflected','permuted'))
    validation_file=HERE/f'{split}-evaluation.pt'
    save_tensor(dict(labels=labels,ap=aps,precision=precisions,known_truth=previous['truth'],
                     restricted_optimistic=optimistic,available=limited),validation_file)
    report=dict(split=split,queries=len(sketches),gallery=len(photos),full_benchmark=True,
        primary='full',score='one_frozen_text_query_cosine_with_original_RGB',
        training=False,gradients=False,augmentation=False,inductive=True,previously_inspected_splits=True,
        reference='beta30-text-baseline-v1',coverage=coverage,protocol=official,
        map_k=map_k,p_k=p_k,checkpoint_sha256=construction['checkpoint_sha256'],
        public_tasks_sha256=construction['public_tasks_sha256'],actions_sha256=sha(actions_file),
        evaluation_sha256=sha(validation_file),prior_AP_sha256=sha(tbl),
        checks=checks,results=outcomes,primary_delta_CI=paired_ci(aps['full']-ap0,labels),
        pair_agreement=pair, known_fine_task=label_diagnosis(split,labels,ap_table,ap0,ids,extra['witnesses'],assets),
        proxy_limits=dict(inside_oracle_gain=float((family.amax(1)-ap0.double()).mean()),
            inside_undominated_upper_gain=float((optimistic-ap0.double()).mean()),
            reached_witness_choice_oracle_gain=float((limited-ap0.double()).mean()),
            switch_mean_min_proxy_gain=float(extra['min_gain'][choices['full']>=0].mean()) if (choices['full']>=0).any() else None,
            fixed_mass_in_permutation=float(extra['unshuffled_control_mass'].mean())),
        better_than_baseline_and_matched_controls=actual_gate,seconds=time.monotonic()-started)
    tmp=HERE/f'{split}.partial'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(HERE/f'{split}.json')
    print('COMPLETE',split,actual_gate,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits',nargs='+',choices=SPLITS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    official=reference.protocol()
    config=json.loads((reference.B/'config.json').read_text())
    assert all(sha(reference.B/n)==h for n,h in config['assets'].items())
    base=SimpleNamespace(**{k:v.double() for k,v in torch.load(reference.B/'constants.pt',weights_only=True,map_location='cuda').items() if not k.startswith('rotation_')})
    construction=json.loads((HERE/'construction.json').read_text())
    assert not construction['benchmark_data_used'] and sha(HERE/'public-tasks.pt')==construction['public_tasks_sha256']
    assets=SimpleNamespace(**torch.load(HERE/'public-tasks.pt',weights_only=True,map_location='cuda'))
    anchors=text_atoms(base)
    for split in args.splits:
        assert not (HERE/f'{split}.json').exists(),split
        evaluate(split,base,assets,anchors,official,construction)


if __name__=='__main__':
    main()
