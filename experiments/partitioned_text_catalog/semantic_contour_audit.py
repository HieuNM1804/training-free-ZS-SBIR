"""Test whether CLIP-localized photo edges help the frozen text score."""
from pathlib import Path
import json
import sys
import time

import torch
from torch.nn.functional import linear, normalize
from torch.utils.data import DataLoader

from run_marginal import entropy, entropy_matched_posterior, load_assets, reference, sha, sketch_logits
from image_data import Images
from native_clip import build_model
from output_kernel_relations_audit import CHECKPOINT, official_paths, parameter_digest
from reader import Reader
from semantic_contour import Layout, agreement, luminance, patch_edges, relative_to_unguided, verify
from text_tangent_audit import evaluate_pairs, pair_inputs


OUT = Path(__file__).resolve().parent
ANCHORS = 601
QUERY_COUNT = 1024


class Contribution:
    def __init__(self, model):
        self.reader = Reader(model)
        self.visual = model.visual
        self.block = self.visual.transformer.resblocks[-1]
        self.attention_result = None
        self.hook = self.block.attn.register_forward_hook(self.capture)

    def capture(self, module, inputs, output):
        self.attention_result = output[0][0].detach()

    def close(self):
        self.hook.remove()
        self.reader.close()

    def read(self, pixels):
        native, local, attention = self.reader(pixels)
        x = self.reader.state
        layer = self.block
        projection = linear(layer.ln_1(x), layer.attn.in_proj_weight, layer.attn.in_proj_bias)
        q, k, v = projection.reshape(50, len(pixels), 3, 12, 64).permute(2, 1, 3, 0, 4).unbind(0)
        alpha = (torch.einsum('bhd,bhkd->bhk', q[:, :, 0], k) / 8).softmax(-1)
        messages = (alpha[..., None] * v).permute(0, 2, 1, 3).reshape(len(pixels), 50, 768)
        contribution = linear(messages, layer.attn.out_proj.weight)
        replay = contribution.sum(1) + layer.attn.out_proj.bias
        error = float((replay - self.attention_result).abs().max())
        assert error < 1e-5, error
        trace = normalize((contribution[:, 1:] @ self.visual.proj).double(), dim=-1)
        return native, local, trace, attention, error


def sketch_contours(paths, layout):
    loader = DataLoader(Images(paths), batch_size=48, shuffle=False, num_workers=2)
    details, radii = [], []
    for i, pixels in enumerate(loader):
        gray = luminance(pixels.cuda())
        if i == 0:
            checks = verify(gray[:5], layout)
        mass, axial = patch_edges(gray)
        detail, radius = layout.descriptor(mass, layout.relations(axial))
        details.append(detail)
        radii.append(radius)
    return torch.cat(details), torch.cat(radii), checks


def photo_components(paths, feats, text, scale, layout, model):
    loader = DataLoader(Images(paths), batch_size=48, shuffle=False, num_workers=2)
    bank = dict(mass=[], axial=[], local=[], contribution=[], attention=[], flat=[], flat_radius=[])
    reader = Contribution(model)
    progress = 0
    errors = dict(native=0., attention=0.)
    try:
        for batch, pixels in enumerate(loader):
            pixels = pixels.cuda()
            native, local, trace, attention, error = reader.read(pixels)
            end = progress + len(pixels)
            errors['native'] = max(errors['native'], float((native - feats[progress:end]).abs().max()))
            errors['attention'] = max(errors['attention'], error)
            mass, axial = patch_edges(luminance(pixels))
            flat, flat_radius = layout.descriptor(mass, layout.relations(axial))
            for key, values in (('mass', mass), ('axial', axial), ('attention', attention), ('flat', flat),
                                ('flat_radius', flat_radius),
                                ('local', (scale * (local.double() @ text.T)).softmax(-1)),
                                ('contribution', (scale * (trace @ text.T)).softmax(-1))):
                original = values.float() if key in ('local', 'contribution') else values
                bank[key].append(original.cpu())
            progress = end
            if batch % 24 == 0:
                print('PHOTOS', progress, len(paths), flush=True)
    finally:
        reader.close()
    assert progress == len(paths) and errors['native'] < 1e-5, errors
    return {key: torch.cat(value) for key, value in bank.items()}, errors


def evaluate(layout, sketch, gallery, pairs, q_prob):
    batches = {}
    integrity = 0.
    q_indices = torch.arange(len(pairs)).repeat_interleave(4)
    order = pairs.flatten()
    for start in range(0, len(order), 64):
        q, p = q_indices[start:start+64], order[start:start+64]
        geom, radial = sketch[0][q], sketch[1][q]
        weights = q_prob[q, :, None]
        components = {name: t[p].cuda() for name, t in gallery.items()}
        reference_geo = agreement(geom, components['flat'])
        reference_radial = agreement(radial, components['flat_radius'])
        relations = layout.relations(components['axial'])
        semantic = (components['contribution'].double() @ weights).squeeze(-1)
        previous_local = (components['local'].double() @ weights).squeeze(-1)
        controls = dict(contribution=semantic, shuffled=semantic.roll(16, dims=1),
                        attention=components['attention'], patch_cls=previous_local)
        if start == 0:
            single = (components['contribution'][0].double() @ weights[0]).squeeze(-1)
            integrity = float((single - semantic[0]).abs().max())
            assert integrity < 1e-10
        scores = dict(unguided=2 * reference_geo - 1)
        for name, gate in controls.items():
            detail, distance = layout.descriptor(components['mass'] * gate, relations)
            aligned = agreement(geom, detail)
            scores[name] = relative_to_unguided(aligned, reference_geo)
            if name == 'contribution':
                scores['absolute_contribution'] = 2 * aligned - 1
                scores['distance_only'] = relative_to_unguided(agreement(radial, distance), reference_radial)
        for name, value in scores.items():
            assert torch.isfinite(value).all() and (value.abs() <= 1 + 1e-12).all()
            batches.setdefault(name, []).append(value.cpu())
    return {key: torch.cat(value).reshape(-1, 2, 2) for key, value in batches.items()}, integrity


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    protocol = reference.protocol()
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((reference.B / 'config.json').read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    old_pairs, text, coarse, pair_digest = pair_inputs(split, labels, photo_labels, coverage)
    paths = official_paths(split, coverage)
    index = torch.arange(QUERY_COUNT) * len(sketches) // QUERY_COUNT
    pairs = old_pairs[index]
    photo_ids, lookup = pairs.unique(return_inverse=True, sorted=True)
    q, p = sketches[index], photos[photo_ids]
    q_prob, _ = entropy_matched_posterior(normalize(q.double(), dim=-1) @ bank['source'][:ANCHORS].T,
                                         entropy(sketch_logits(constants, q)), bank['photo_scale'])
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(ckpt.state_dict()).float().cuda().eval().requires_grad_(False)
    del ckpt
    model_sha = config['clip_parameter_sha256']
    assert parameter_digest(model) == model_sha
    layout = Layout.grid(q.device)
    local = sketch_contours([paths['sketch'][i] for i in index.tolist()], layout)
    photo, enc_checks = photo_components([paths['photo'][i] for i in photo_ids.tolist()], p, bank['target'][:ANCHORS],
                                         bank['photo_scale'], layout, model)
    assert parameter_digest(model) == model_sha
    assert all(v.grad is None and not v.requires_grad for v in model.parameters())
    scores, batch_error = evaluate(layout, local[:2], photo, lookup, q_prob)
    raw = (normalize(q.double(), dim=-1)[:, None, None] * normalize(p.double(), dim=-1)[lookup]).sum(-1)
    scores['raw'] = raw.cpu()
    gold, originals, neutral = labels[index], text[index], coarse[index]
    results = evaluate_pairs(gold, scores, originals, neutral)
    hard = results['hard']['all']['scores']
    primary = hard['text_with_contribution']['class_macro_win']
    delta = {name: primary - hard[name]['class_macro_win'] for name in
             ('conditional_text', 'text_with_shuffled', 'text_with_attention',
              'text_with_unguided', 'text_with_distance_only')}
    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(index=index, labels=gold, pairs=pairs, text=originals, coarse=neutral, visual=scores), evidence)
    report = dict(split=split, diagnostic_only=True, full_gallery_metrics=False, training=False,
                  gradients=False, augmentation=False, sample_queries=len(index), unique_pair_photos=len(photo_ids),
                  protocol=protocol, coverage=coverage, model_sha256=model_sha, catalog_sha256=catalog['text_bank_sha256'],
                  prior_pair_sha256=pair_digest, evidence_sha256=sha(evidence),
                  checks=dict(contour=local[2], encoder=enc_checks, batched_query_error=batch_error),
                  results=results, primary_differences=delta, gate_passed=all(v > 0 for v in delta.values()),
                  seconds=time.monotonic() - started)
    target = OUT / f'{split}.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(target)
    print('COMPLETE', split, json.dumps(dict(primary=delta, checks=report['checks'], gate=report['gate_passed'])),
          flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
