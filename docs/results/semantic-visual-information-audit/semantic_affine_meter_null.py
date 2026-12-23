"""Exercise a signed visual measurement under a known affine null, using only ordinary image encodings."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from gain_budget import all_paths, sha
from geometry import p, read
from images import Images


SEED = 42
SAMPLE = 256
ALPHA = .5


@torch.inference_mode()
def ordinary_features(model, paths):
    loader = DataLoader(Images(paths),batch_size=192,num_workers=4,pin_memory=True,shuffle=False)
    blocks = []
    for image in loader:
        raw = model.encode_image(image.cuda(non_blocking=True).half())
        blocks.append(raw.double())
    return torch.cat(blocks)


def quantiles(values):
    return np.quantile(values,[.1,.5,.9]).tolist()


@torch.inference_mode()
def run(split):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    previous = np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False)
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    ids = np.sort(np.random.default_rng(SEED).choice(len(previous["query_ids"]),SAMPLE,replace=False))
    nominated = torch.as_tensor(previous["word_ids"][ids],device="cuda")
    text = torch.load(p/"photo.pt",weights_only=True).cuda().double()
    dif = text[nominated[:,0,None]] - text[nominated[:,1:]]
    _, photo_cache, _ = read("photo")
    public_gallery = meta["gallery_ids"].numpy()
    bank = photo_cache[public_gallery]
    # Endpoints depend only on two public words and the unlabeled gallery.
    endpoints_a, endpoints_b = [], []
    for axes in dif.flatten(0,1).split(128):
        values = axes.float() @ bank.T
        endpoints_a.append(values.argmax(dim=1))
        endpoints_b.append(values.argmin(dim=1))
    group_a,group_b = [torch.cat(v).cpu().numpy().reshape(SAMPLE,7) for v in (endpoints_a,endpoints_b)]
    images, inverse = np.unique(np.stack((group_a,group_b)),return_inverse=True)
    inverse = inverse.reshape(2,SAMPLE,7)
    gallery_paths = all_paths("photo")
    query_paths = all_paths("sketch")
    source_rows = meta["query_ids"].numpy()[ids]
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    q = ordinary_features(model,[query_paths[i] for i in source_rows])[:,None,:]
    pictures = ordinary_features(model,[gallery_paths[i] for i in public_gallery[images]])
    # No mixed image is ever presented to CLIP in this control.
    a,b = pictures[inverse[0]],pictures[inverse[1]]
    h_a,h_b,h_q = [(v*dif).sum(dim=-1) for v in (a,b,q)]
    measured = h_q / q.norm(dim=-1)
    root = (h_a + ALPHA*h_q/(1-ALPHA))/(h_a-h_b)
    valid = (h_a>0) & (h_b<0) & (root>=0) & (root<=1)
    at = (1-root[:,:,None])*a + root[:,:,None]*b
    mixture = (1-ALPHA)*at + ALPHA*q
    zero = (mixture*dif).sum(dim=-1)
    h_at = (at*dif).sum(dim=-1)
    raw_estimate = -(1-ALPHA)/ALPHA * h_at/q.norm(dim=-1)
    naive = -(1-ALPHA)/ALPHA * h_at/at.norm(dim=-1)
    ratio = q.norm(dim=-1)/at.norm(dim=-1)
    if not valid.any() or zero[valid].abs().max().item()>1e-10:
        raise ValueError("No valid interior zero or the analytic zero is incorrect")
    if (measured[valid]-raw_estimate[valid]).abs().max().item()>1e-10:
        raise ValueError("The affine-null prediction failed")
    if (naive[valid]-(measured*ratio)[valid]).abs().max().item()>1e-10:
        raise ValueError("The extra gain factor is not explained by the norms")
    # Rankings compare the seven measured margins inside each individual sketch.
    i,j = torch.triu_indices(7,7,offset=1,device="cuda")
    truth_diff = measured[:,i]-measured[:,j]
    naive_diff = naive[:,i]-naive[:,j]
    eligible = valid[:,i] & valid[:,j] & (truth_diff.abs()>1e-10) & (naive_diff.abs()>1e-10)
    reversal = eligible & (truth_diff*naive_diff<0)
    cache_cos = (normalize(pictures,dim=-1)*normalize(bank[images].double(),dim=-1)).sum(-1)
    out = p/f"measurement-affine-{split}.npz"
    np.savez_compressed(out,query_ids=ids,word_ids=nominated.cpu().numpy(),endpoints=np.stack((group_a,group_b)),
                        root=root.cpu().numpy(),usable=valid.cpu().numpy(),native_margin=measured.cpu().numpy(),
                        consistent=raw_estimate.cpu().numpy(),naive=naive.cpu().numpy(),ratio=ratio.cpu().numpy(),
                        eligible=eligible.cpu().numpy(),reversal=reversal.cpu().numpy())
    report={"split":split,"seed":SEED,"queries":SAMPLE,"contrasts":7,"alpha":ALPHA,"interior":int(valid.sum()),
            "total":int(valid.numel()),"unique_gallery_photos_read":len(images),"max_abs_error_consistent":float((raw_estimate-measured)[valid].abs().max()),
            "p10_median_p90_abs_naive_error":quantiles((naive-measured)[valid].abs().cpu().numpy()),
            "p10_median_p90_abs_original_margin":quantiles(measured[valid].abs().cpu().numpy()),
            "p10_median_p90_norm_gain":quantiles(ratio[valid].cpu().numpy()),"eligible_order_tests":int(eligible.sum()),
            "reversed_order_tests":int(reversal.sum()),"percent_reversed":float(100*reversal.sum().double()/eligible.sum()),
            "min_cosine_with_archived_gallery_features":float(cache_cos.min()),"archive_sha256":sha(out),"code_sha256":sha(Path(__file__)),
            "evaluation":"Analytic affine interpolation of native pre-L2 visual features. No mixed pixels or retrieval metrics."}
    (p/f"measurement-affine-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("sketchy_1","sketchy_2"):
        raise ValueError("Choose an official Sketchy split")
    run(sys.argv[1])
