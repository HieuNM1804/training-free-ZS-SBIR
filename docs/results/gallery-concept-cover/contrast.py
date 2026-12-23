"""Read-only gallery inventory inference and full unseen retrieval controls."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE = Path('/kaggle/working/clip-rank')
OUT = BASE / 'gallery-concept-cover'
sys.path.insert(0, str(BASE / 'latent-subject-inversion'))
from run import load, official_rows
from gallery_concept_cover import concept_cover
from run import visual_populations


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    started = time.monotonic()
    classes = json.loads((BASE / 'classes.json').read_text())[split]
    gallery, _, labels, gallery_ids = load('photo', classes)
    query, flipped, targets, query_ids = load('sketch', classes)
    expected = {'sketchy_1': (14179, 17100), 'sketchy_2': (12694, 12552)}
    assert (len(query), len(gallery)) == expected[split]
    drawing, photo = [torch.load(BASE/f'{name}.pt', weights_only=True).cuda()
                      for name in ('drawing', 'photo')]
    gp = 100 * (gallery @ photo.T)
    qp = 100 * (query @ drawing.T)
    fp = 100 * (flipped @ drawing.T)
    _, member = visual_populations(gallery, 128, np.random.SeedSequence([42,128,0]))
    center = member @ gp.double() / member.sum(1,keepdim=True)
    i,j = torch.triu_indices(128,128,offset=1,device='cuda')
    contrast = (center[i]-center[j]).abs()
    cover, gains = concept_cover(contrast)
    inventories = {f'contrast{n}':cover[:n] for n in (32,64,128)}
    words = json.loads((BASE / 'words.json').read_text())
    inventory_report = {name: [words[i] for i in selected]
                        for name, selected in inventories.items()}
    (OUT/f'contrast-inventory-{split}.json').write_text(json.dumps(dict(
        inventories=inventory_report, ids=inventories, marginal_gains=gains), indent=2))
    cutoff = 200 if split == 'sketchy_2' else len(gallery)
    level = torch.linspace(.75, -.75, cutoff)
    ordered = torch.stack((level, (1-level.square()).sqrt()), 1)
    unit = torch.tensor([[1., 0.]])
    values = {}
    scores_percent = {}
    for name, selected in inventories.items():
        q = (qp[:, selected].softmax(1) + fp[:, selected].softmax(1)) / 2
        g = gp[:, selected].softmax(1)
        chunks = []
        for first in range(0, len(query), 128):
            last = min(first+128, len(query))
            score = q[first:last] @ g.T
            chunks.append(official_rows(score, labels, targets[first:last], split, unit, ordered))
        result = np.concatenate(chunks)
        assert result.shape == (len(query), 2) and np.isfinite(result).all()
        values[name] = result
        scores_percent[name] = (result.mean(0, dtype=np.float64)*100).tolist()
        report = dict(split=split, queries=len(query), gallery=len(gallery), seed=42,
                      diagnostic_only=True, scores_percent=scores_percent,
                      completed=len(values), total=len(inventories),
                      elapsed_seconds=time.monotonic()-started)
        temp = OUT/f'contrast-{split}.tmp'
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(OUT/f'contrast-{split}.json')
        print(name, scores_percent[name], flush=True)
    np.savez_compressed(OUT/f'contrast-rows-{split}.npz', query_ids=query_ids, **values)

if __name__ == '__main__':
    main(sys.argv[1])
