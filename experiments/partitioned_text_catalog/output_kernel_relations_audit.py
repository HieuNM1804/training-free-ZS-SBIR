"""Test the projected-out patch relation channel against fixed retrieval pairs."""
from pathlib import Path
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from run_marginal import entropy, entropy_matched_posterior, load_assets, reference, sha, sketch_logits
from image_data import Images
from native_clip import build_model
from output_kernel_relations import geometry_scores, verify_scores, word_coordinates
from reader import Reader
from text_tangent_audit import evaluate_pairs, pair_inputs


OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
ANCHORS = 601
QUERY_COUNT = 1024


def official_paths(split, coverage):
    data = reference.P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    names = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    paths = {}
    for role in ('sketch', 'photo'):
        order = []
        for shard in range(4):
            entries, _, _ = torch.load(data / f'tu-{role}-{shard}.pt', weights_only=True, map_location='cpu')
            order.extend(path for path in entries if Path(path).parent.name in names)
        assert len(order) == coverage[role]['count']
        assert hashlib.sha256('\n'.join(order).encode()).hexdigest() == coverage[role]['path_sha256']
        paths[role] = order
    return paths


def parameter_digest(model):
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class LocalFeatures:
    def __init__(self, model):
        self.reader = Reader(model)
        self.hidden = None
        self.projector = model.visual.proj.detach().double()
        self.hook = model.visual.ln_post.register_forward_hook(self.capture)

    def capture(self, module, inputs, output):
        if output.ndim == 3:
            self.hidden = output

    def close(self):
        self.hook.remove()
        self.reader.close()

    def encode(self, paths, features, text, scale, split, role):
        loader = DataLoader(Images(paths), batch_size=48, shuffle=False, num_workers=2)
        patch_words = torch.empty((len(paths), 49, ANCHORS), dtype=torch.float64)
        states = torch.empty((len(paths), 49, len(self.projector)), dtype=torch.float32)
        start = 0
        error = 0.
        replay = 0.
        for batch, pixels in enumerate(loader):
            self.hidden = None
            native, local, attention = self.reader(pixels.cuda())
            end = start + len(pixels)
            assert self.hidden.shape == (len(pixels), 49, self.projector.shape[0])
            error = max(error, float((native - features[start:end]).abs().max()))
            if batch == 0:
                rebuilt = normalize(self.hidden.double() @ self.projector, dim=-1)
                replay = float((rebuilt - local.double()).abs().max())
            patch_words[start:end] = word_coordinates(local, attention, text, scale).cpu()
            states[start:end] = self.hidden.cpu()
            start = end
            if batch % 24 == 0:
                print('ENCODED', split, role, start, flush=True)
        assert start == len(paths) and max(error, replay) < 1e-5
        return states, patch_words, dict(image_replay_error=error, local_replay_error=replay)


def project(states, basis):
    # Remove a coordinate origin within each image before projection to improve roundoff.
    hidden = states.cuda().double()
    features = (hidden - hidden[:, :1]) @ basis
    return features.split((512, 256), dim=-1)


def assess(query, gallery, pairs, weights, basis):
    queries = torch.arange(len(pairs)).repeat_interleave(4)
    lookup = pairs.flatten()
    batches = {}
    checks = None
    for lo in range(0, len(lookup), 32):
        hi = lo + 32
        q, p = queries[lo:hi], lookup[lo:hi]
        q_fields = project(query[0][q], basis)
        p_fields = project(gallery[0][p], basis)
        qw, pw = query[1][q].cuda(), gallery[1][p].cuda()
        w = weights[q]
        scores = geometry_scores(q_fields, p_fields, qw, pw, w)
        if lo == 0:
            checks = verify_scores(tuple(t[:2] for t in q_fields), tuple(t[:2] for t in p_fields),
                                   qw[:2], pw[:2], w[:2])
        for name, v in scores.items():
            assert torch.isfinite(v).all() and (v.abs() <= 1 + 1e-12).all()
            batches.setdefault(name, []).append(v.cpu())
    return {name: torch.cat(values).reshape(-1, 2, 2) for name, values in batches.items()}, checks


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    protocol = reference.protocol()
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    reference_config = json.loads((reference.B / 'config.json').read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    old_pairs, old_score, old_coarse, pair_sha = pair_inputs(split, labels, photo_labels, coverage)
    order = official_paths(split, coverage)
    index = torch.arange(QUERY_COUNT) * len(sketches) // QUERY_COUNT
    pairs = old_pairs[index]
    photo_ids, lookup = pairs.unique(sorted=True, return_inverse=True)
    q = sketches[index]
    p = photos[photo_ids]
    text = {'sketch': bank['source'][:ANCHORS], 'photo': bank['target'][:ANCHORS]}
    weights, _ = entropy_matched_posterior(normalize(q.double(), dim=-1) @ text['sketch'].T,
                                           entropy(sketch_logits(constants, q)), bank['photo_scale'])
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(ckpt.state_dict()).float().cuda().eval().requires_grad_(False)
    del ckpt
    model_sha = reference_config['clip_parameter_sha256']
    assert parameter_digest(model) == model_sha
    reader = LocalFeatures(model)
    projector = reader.projector
    basis, upper = torch.linalg.qr(projector, mode='complete')
    assert projector.shape == (768, 512) and (upper[:512].diagonal().abs() > 1e-8).all()
    null_error = float((basis[:, 512:].T @ projector).abs().max())
    assert null_error < 1e-12
    query = reader.encode([order['sketch'][i] for i in index.tolist()], q, text['sketch'],
                          bank['photo_scale'], split, 'sketch')
    gallery = reader.encode([order['photo'][i] for i in photo_ids.tolist()], p, text['photo'],
                            bank['photo_scale'], split, 'photo')
    reader.close()
    assert parameter_digest(model) == model_sha
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.parameters())
    scores, math_checks = assess(query, gallery, lookup, weights, basis)
    raw_q = normalize(q.double(), dim=-1)
    raw_p = normalize(p.double(), dim=-1)[lookup]
    scores['raw'] = (raw_q[:, None, None] * raw_p).sum(-1).cpu()
    selected_labels, semantic, coarse = labels[index], old_score[index], old_coarse[index]
    outcomes = evaluate_pairs(selected_labels, scores, semantic, coarse)
    measures = outcomes['hard']['all']['scores']
    primary = measures['text_with_null_gram']['class_macro_win']
    comparisons = {mode: primary - measures[mode]['class_macro_win'] for mode in
                   ('conditional_text', 'text_with_visible_gram', 'text_with_null_diagonal',
                    'text_with_null_permuted', 'text_with_raw')}
    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(index=index, labels=selected_labels, pairs=pairs, text=semantic, coarse=coarse,
                    visual=scores), evidence)
    result = dict(split=split, full_gallery_metrics=False, diagnostic_only=True,
                  training=False, augmentation=False, gradients=False, exact_coverage=coverage, protocol=protocol,
                  sample_queries=len(index), unique_pair_photos=len(photo_ids),
                  parameter_sha256=model_sha, public_catalog_sha256=catalog['text_bank_sha256'],
                  pair_source_sha256=pair_sha, evidence_sha256=sha(evidence),
                  checks=dict(null_projection_max_error=null_error, sketch=query[2], photo=gallery[2], **math_checks),
                  results=outcomes, primary_differences=comparisons,
                  gate_passed=all(x > 0 for x in comparisons.values()), seconds=time.monotonic() - start)
    target = OUT / f'{split}.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
    print('COMPLETE', split, json.dumps(dict(checks=result['checks'], primary=comparisons,
                                            gate=result['gate_passed'])), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
