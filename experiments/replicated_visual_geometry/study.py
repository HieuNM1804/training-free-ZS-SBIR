"""Predeclared two-Sketchy pilot with historical B1 and a single visual cosine."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from experiments.query_cue_dependence import study as base
from tf_sbir import replicated_visual_geometry as method


@torch.inference_mode()
def run(split, output):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, 'pilot', 601, 10)
    anchors = torch.load(base.REF / 'anchors.pt', weights_only=True, mmap=True)
    geom = method.VisualGeometry(anchors['native'].cuda(), anchors['patch'].cuda())
    rawq, rawg, *unused = base.evaluate.load_split(base.CACHE, split)
    def read(raw, rows):
        out = {}
        for part in np.array_split(rows, max(1, (len(rows) + 255) // 256)):
            vec = geom.embed(raw['native'][part], raw['patch'][part])
            for key, value in vec.items():
                out.setdefault(key, []).append(value)
        return {key: torch.cat(chunks) for key, chunks in out.items()}
    a = read(rawq, idx)
    b = read(rawg, np.arange(len(gl)))
    one = geom.embed(rawq['native'][idx[:1]], rawq['patch'][idx[:1]])
    single_error = max(float((v - a[k][:1]).abs().max()) for k, v in one.items())
    assert single_error < 1e-6
    torch.testing.assert_close(a['white_patch'], q['v'], atol=2e-6, rtol=0)
    assert len(gl) == {'sketchy_1': 17100, 'sketchy_2': 12552}[split]
    mk, pk = (200, 200) if split == 'sketchy_2' else (0, 100)
    observations = {}
    for i in range(0, len(idx), 32):
        sl = slice(i, i + 32)
        text = q['b1_unit'][sl] @ g['u'].T
        agreement = q['p'][sl] @ g['p'].T
        dual = q['b1_dual'][sl] @ g['h'].T
        scores = {'b1': text}
        for name in a:
            visual = a[name][sl] @ b[name].T
            scores['visual/' + name] = visual
            scores['fusion/' + name] = .75 * text + .25 * visual
            scores['agreement/' + name] = agreement * ((dual + visual) / 2)
        for key, score in scores.items():
            score = score.cpu()
            values = base.evaluate.batched_metrics(score, ql[sl], gl, mk, pk)
            if i % 256 == 0:
                check = base.evaluate.evaluate_batch([(score[0], ql[i])], gl, mk, pk)
                torch.testing.assert_close(values[:1], check, atol=1e-6, rtol=0)
            observations.setdefault(key, []).append(values)
    results = {k: torch.cat(v).numpy() for k, v in observations.items()}
    assert all(v.shape == (len(idx), 2) and np.isfinite(v).all() for v in results.values())
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (split + '.npz')
    np.savez_compressed(archive, **results, query_ids=idx, classes=ql.numpy())
    sources = base.sources()
    for f in (Path(__file__), Path(method.__file__), Path(base.encode.__file__)):
        sources[f.relative_to(base.ROOT).as_posix()] = base.encode.sha(f)
    report = dict(scores={k: (v.mean(0, dtype=float)*100).tolist() for k, v in results.items()},
                  seed=42, k=601, beta=10, hardware=torch.cuda.get_device_name(), sources=sources,
                  single_error=single_error, anchors=meta['rows'], rows_excluded=meta['rows_excluded'],
                  split=split, queries=len(idx), photos=len(gl), coverage=coverage, bank=meta['bank_sha256'],
                  replay_error=err, seconds=time.monotonic()-start, archive_sha256=base.encode.sha(archive))
    base.encode.write_json(archive.with_suffix('.json'), report)
    print(report['scores'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['sketchy_1', 'sketchy_2'])
    p.add_argument('output', type=Path)
    run(**vars(p.parse_args()))
