"""Swap which sketch supplies the conditioning text, with identical gallery rows."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import zipfile

import numpy as np
import torch
from torch.nn.functional import normalize

from instance_crossover import HERE, PREVIOUS, all_copy_rows, interval, matched_triplets, reference, relative, sha


def paired_summary(x,y):
    valid = np.isfinite(x)
    return interval(x[valid],y[valid]) if valid.any() else None


@torch.inference_mode()
def run(split, base):
    original = json.loads((HERE / (split + ".json")).read_text())
    full = json.loads((PREVIOUS / (split + ".json")).read_text())
    data_file = HERE / (split + "-evidence.pt")
    assert sha(data_file)==original["evidence_sha256"]
    ev = torch.load(data_file,weights_only=True,map_location="cpu")
    older = torch.load(PREVIOUS / (split + "-evidence.pt"),weights_only=True,map_location="cpu")["diagnostic"]
    raw,gallery,y,target,_ = reference.load_split(split)
    ids = ev["indices"]
    labels = y[ids].numpy()
    q = reference.query(base, raw[ids], k=8, beta=30.)
    text = (q @ gallery.T).double()
    cosine = normalize(raw[ids].double()) @ normalize(gallery.double()).T
    positions = {j:i for i,j in enumerate(ids.tolist())}
    donors = ev["donors"]
    copies = all_copy_rows(gallery) if "paired" in older["donors"] else None
    data = {}
    for scope in ("gallery","precision_cutoff"):
        # Axes are anchor sketch, source of conditioning text, source of visual score.
        data[scope] = np.full((len(ids),3,2),np.nan)
    matches = np.full(len(ids),-1)
    names = original["conditions"]
    for i,b_raw in enumerate(donors["other_same_class"].tolist()):
        if b_raw < 0:
            continue
        b = positions[b_raw]
        c = positions[int(donors["wrong_random"][i])]
        matches[i] = b
        assert labels[i] == labels[b] and labels[i] != labels[c]
        omit = set(older["excluded_gallery_rows"][i].tolist())
        if copies:
            for key in ("other_same_class","wrong_random","wrong_matched_text"):
                j = positions[int(donors[key][i])]
                omit.update(copies[int(older["donors"]["paired"][j])])
        keep = np.ones(len(gallery),dtype=bool)
        keep[list(omit)] = False
        kept = np.flatnonzero(keep)
        relevant = target.numpy() == labels[i]
        visual = cosine[[i,b]]
        for h,z in enumerate((i,b,c)):
            scores = torch.cat((text[z:z+1],visual)).cpu().numpy()
            head = kept[np.argsort(-scores[0,kept],kind="stable")[:full["p_k"]]]
            for scope, rows in (("gallery",kept),("precision_cutoff",head)):
                triplets = matched_triplets(scores[0],relevant,rows)
                data[scope][i,h] = relative(scores,triplets)[1:]
                if h == 0:
                    previous = ev["category"][scope][i,[names.index("original"),names.index("other_same_class")]].numpy()
                    np.testing.assert_allclose(data[scope][i,h],previous,rtol=0,atol=1e-12,equal_nan=True)
    summaries = {}
    for scope, rows in data.items():
        # Each contrast is taken between native scores of A and B on the same triplets.
        b_minus_a = rows[:,:,1] - rows[:,:,0]
        interaction = (b_minus_a[:,0] - b_minus_a[:,1]) / 2
        summary = dict(B_minus_A_given_text_A=paired_summary(b_minus_a[:,0],labels),
                       B_minus_A_given_text_B=paired_summary(b_minus_a[:,1],labels),
                       B_minus_A_given_unrelated_text=paired_summary(b_minus_a[:,2],labels),
                       different_sketch_minus_own_symmetric=paired_summary(interaction,labels))
        caliper = ev["gaps"].numpy() <= .01
        delta = (ev["category"][scope][:,names.index("other_same_class")] -
                 ev["category"][scope][:,names.index("wrong_matched_text")]).numpy()
        summary["same_minus_wrong_text_gap_at_most_001"] = paired_summary(np.where(caliper,delta,np.nan),labels)
        summaries[scope] = summary
    result = dict(split=split,post_primary_diagnostic=True,eligible_for_method_table=False,conditions=["text_A","text_B","unrelated_text"],
                  visual=["native_A","native_B"],queries=len(ids),source_evidence_sha256=sha(data_file),summaries=summaries)
    tensors = dict(ids=ids,partners=torch.from_numpy(matches),labels=y[ids],
                   regions={n:torch.from_numpy(rows) for n,rows in data.items()})
    aux = HERE / (split+"-reverse.pt")
    tmp = aux.with_suffix(".partial")
    torch.save(tensors,tmp)
    tmp.replace(aux)
    result["evidence_sha256"] = sha(aux)
    f = HERE / (split+"-reverse.json")
    tmp = f.with_suffix(".partial")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(f)
    print(split,[summaries["gallery"][n]["query_mean"] for n in (
        "B_minus_A_given_text_A","B_minus_A_given_text_B","B_minus_A_given_unrelated_text","different_sketch_minus_own_symmetric")],flush=True)


def verify_and_package():
    names = ["reversed_condition.py","reversed_protocol.md","reverse-manifest.json"]
    manifest = json.loads((HERE/"reverse-manifest.json").read_text())
    assert all(sha(HERE/n)==digest for n,digest in manifest["hashes"].items())
    results = {}
    for split in ("sketchy_1","sketchy_2","tuberlin"):
        summary = json.loads((HERE/(split+"-reverse.json")).read_text())
        arrays = torch.load(HERE/(split+"-reverse.pt"),map_location="cpu",weights_only=True)
        assert sha(HERE/(split+"-reverse.pt"))==summary["evidence_sha256"]
        initial = torch.load(HERE/(split+"-evidence.pt"),map_location="cpu",weights_only=True)
        first = json.loads((HERE/(split+".json")).read_text())
        assert initial["indices"].equal(arrays["ids"])
        for scope, values in arrays["regions"].items():
            effects = summary["summaries"][scope]
            a_not_own = values[:,1,0]
            b_not_own = values[:,0,1]
            direct = ((a_not_own-values[:,0,0])+(b_not_own-values[:,1,1]))/2
            verified = effects["different_sketch_minus_own_symmetric"]
            assert abs(float(direct.nanmean())-verified["query_mean"])<1e-12 and int(direct.isfinite().sum())==verified["queries"]
            neutral = values[:,2,1]-values[:,2,0]
            assert abs(float(neutral.nanmean())-effects["B_minus_A_given_unrelated_text"]["query_mean"])<1e-12
            tighter = initial["category"][scope][initial["gaps"]<=.01]
            ix = first["conditions"]
            diff = tighter[:,ix.index("other_same_class")]-tighter[:,ix.index("wrong_matched_text")]
            assert abs(float(diff.nanmean())-effects["same_minus_wrong_text_gap_at_most_001"]["query_mean"])<1e-12
        names.extend((split+"-reverse.pt",split+"-reverse.json"))
        results[split] = dict(queries=len(arrays["ids"]),primary_comparisons_replayed=True,interactions_replayed=True)
    (HERE/"reverse-validation.json").write_text(json.dumps(results,indent=2))
    names.append("reverse-validation.json")
    tmp = HERE/"reverse-evidence.partial"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(HERE/n,n)
        z.writestr("manifest.json",json.dumps({n:sha(HERE/n) for n in names},indent=2))
    tmp.replace(HERE/"reverse-evidence.zip")
    print("VERIFIED",sha(HERE/"reverse-evidence.zip"),flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["--verify"]:
        verify_and_package()
    else:
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        constants=torch.load(reference.B/"constants.pt",map_location="cuda",weights_only=True)
        model=SimpleNamespace(**{k:v.double() for k,v in constants.items() if not k.startswith("rotation_")})
        for s in sys.argv[1:]:
            assert s in ("sketchy_1","sketchy_2","tuberlin") and not (HERE/(s+"-reverse.json")).exists()
            run(s,model)
