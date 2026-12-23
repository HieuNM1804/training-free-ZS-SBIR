"""Choose one query transform using globally class-disjoint seen data only."""
from pathlib import Path
import json, sys, torch
from torch.nn.functional import normalize
from torchmetrics.functional.retrieval import retrieval_average_precision
from text_encoder import FrozenTextEncoder, EXPECTED
from text_anchor import TextAnchor

P = Path('/kaggle/working/clip-rank')
O = P / 'anchor-seen-v1'


@torch.inference_mode()
def run(dataset, family='anchor'):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = P / 'strict-seen-development-v2' / dataset
    manifest = json.loads((root / 'complete.json').read_text())
    assert manifest['canonical_overlap'] == manifest['wordnet_noun_synset_overlap'] == 0
    assert manifest['exclusion_scope'] == 'all three benchmarks'
    qd = torch.load(root / 'sketch.pt', weights_only=True)
    gd = torch.load(root / 'photo.pt', weights_only=True)
    queries = qd['features'].cuda()
    gallery = normalize(gd['features'].cuda(), dim=-1)
    qlabels, glabels = qd['labels'], gd['labels']
    encoder = FrozenTextEncoder()
    if family == 'denoise':
        from text_denoise import TextDenoise
        constructor = TextDenoise
    elif family == 'centering':
        from text_centering import TextCentering
        constructor = TextCentering
    elif family == 'shared':
        from text_shared import TextShared
        constructor = TextShared
    elif family == 'frequent':
        from text_frequent import TextFrequent
        constructor = TextFrequent
    elif family == 'rotationquery':
        from text_rotation_query import TextRotationQuery
        constructor = TextRotationQuery
    elif family == 'affine':
        from text_affine import TextAffine
        constructor = TextAffine
    elif family == 'coordinates':
        from text_coordinates import TextCoordinates
        constructor = TextCoordinates
    elif family == 'captionwords':
        from text_caption_words import TextCaptionWords
        constructor = TextCaptionWords
    elif family == 'localcontrast':
        from text_local_contrast import TextLocalContrast
        constructor = TextLocalContrast
    elif family in ['entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_entropy import TextEntropy
        constructor = TextEntropy
    elif family == 'commonjoint':
        from text_common_joint import TextCommonJoint
        constructor = TextCommonJoint
    elif family == 'synset':
        from text_synset import TextSynset
        constructor = TextSynset
    elif family == 'commongeometry':
        from text_common_geometry import TextCommonGeometry
        constructor = TextCommonGeometry
    elif family in ['commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_common_refined import TextCommonRefined
        constructor = TextCommonRefined
    elif family == 'common':
        from text_common import TextCommon
        constructor = TextCommon
    elif family == 'coherent':
        from text_coherent import TextCoherent
        constructor = TextCoherent
    elif family == 'adaptive':
        from text_adaptive import TextAdaptive
        constructor = TextAdaptive
    elif family in ['refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_refined import TextRefined
        constructor = TextRefined
    elif family == 'targetfusion':
        from text_target_fusion import TextTargetFusion
        constructor = TextTargetFusion
    elif family in ['output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_output_wording import TextOutputWording
        constructor = TextOutputWording
    elif family == 'target':
        from text_target_spectral import TextTargetSpectral
        constructor = TextTargetSpectral
    elif family == 'softtoken':
        from text_softtoken import TextSoftToken
        constructor = TextSoftToken
    elif family == 'nonnegative':
        from text_nonnegative import TextNonnegative
        constructor = TextNonnegative
    elif family in ['fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_fusion import TextFusion
        constructor = TextFusion
    elif family in ['spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        from text_spectral import TextSpectral
        constructor = TextSpectral
    elif family == 'joint':
        from text_joint import TextJoint
        constructor = TextJoint
    elif family == 'lexicon':
        from text_lexicon import TextLexicon
        constructor = TextLexicon
    elif family == 'density':
        from text_density import TextDensity
        constructor = TextDensity
    elif family == 'gloss':
        from text_gloss import TextGloss
        constructor = TextGloss
    elif family == 'caption':
        from text_caption import TextCaption
        constructor = TextCaption
    elif family == 'language':
        from text_language import TextLanguage
        constructor = TextLanguage
    elif family == 'posterior':
        from text_posterior import TextPosterior
        constructor = TextPosterior
    elif family == 'orthogonal':
        from text_orthogonal import TextOrthogonal
        constructor = TextOrthogonal
    elif family == 'centered':
        from text_centered_pursuit import TextCenteredPursuit
        constructor = TextCenteredPursuit
    elif family == 'pursuit':
        from text_pursuit import TextPursuit
        constructor = TextPursuit
    elif family == 'contrast':
        from text_contrast import TextContrast
        constructor = TextContrast
    else:
        assert family == 'anchor'
        constructor = TextAnchor
    options = {}
    if family in ['contrast', 'pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
        chosen = json.loads((P / 'denoise-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['source_rank'] = int(chosen['selected'].split('_')[1])
    if family in ['pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
        chosen = json.loads((P / 'contrast-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['target_rank'] = int(chosen['selected'].split('_')[1])
    if family in ['language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
        chosen = json.loads((P / 'posterior-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['posterior_key'] = chosen['selected']
    if family in ['spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'joint-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['geometry'] = chosen['selected']
    if family in ['fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'spectral-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['spectral'] = chosen['selected']
    if family in ['output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'target-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['target_choice'] = chosen['selected']
    if family in ['refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'targetfusion-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['fusion'] = chosen['selected']
    if family in ['commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'common-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['minimum'] = int(chosen['selected'].split('_')[1])
    if family in ['entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
        chosen = json.loads((P / 'commongeometry-seen-v1/selection.json').read_text())
        assert chosen['unseen_metrics_used'] is False
        options['common_geometry'] = chosen['selected']
    method = constructor(encoder, json.loads((P / 'words.json').read_text()), **options)
    variants = method.variants(queries)
    sample = method.variants(queries[:1])
    for name in variants:
        assert torch.allclose(variants[name][:1], sample[name], atol=1e-6, rtol=1e-6)
    reports = {}
    for name, transformed in variants.items():
        values = torch.empty(len(queries))
        for i, row in enumerate(transformed):
            scores = torch.nn.functional.cosine_similarity(row[None], gallery).cpu()
            values[i] = retrieval_average_precision(scores, qlabels[i] == glabels)
        macro = torch.stack([values[qlabels == c].mean() for c in qlabels.unique()]).mean()
        reports[name] = {'micro_mAP': float(values.mean()), 'macro_mAP': float(macro)}
        print(dataset, name, reports[name], flush=True)
        (O / (dataset + '-progress.json')).write_text(json.dumps(reports, indent=2))
    encoder.verify()
    result = dict(dataset=dataset, reports=reports, queries=len(queries), gallery=len(gallery),
        checkpoint_parameter_sha256=EXPECTED, development_only=True,
        cache='strict-seen-development-v2', photo_word_scores=False, training=False, options=options)
    (O / (dataset + '.json')).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    family = sys.argv[2] if len(sys.argv)>2 else 'anchor'
    if family in ['denoise', 'contrast', 'pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
        O = P / (family+'-seen-v1')
    O.mkdir(exist_ok=True)
    run(sys.argv[1], family)
