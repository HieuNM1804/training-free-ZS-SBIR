"""Full, unmodified KD-SBIR evaluator for a parameter-free text bottleneck."""
from pathlib import Path
import ast, hashlib, json, sys, time
import torch
from text_encoder import FrozenTextEncoder, EXPECTED
from text_top1 import TextTop1
from run_manifest import capture
from original_data import load_split, _retrieval_metrics

P = Path('/kaggle/working/clip-rank')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    official = ast.parse((P / 'official/model.py').read_text())
    local = ast.parse((P / 'kd_eval.py').read_text())
    def function(tree):
        return next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_retrieval_metrics')
    assert ast.dump(function(official)) == ast.dump(function(local))
    tree = ast.parse((P / 'official/data_config.py').read_text())
    expected = ast.literal_eval(tree.body[0].value)
    actual = json.loads((P / 'sketchy/classes.json').read_text())
    for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
        assert set(actual[split]) == set(expected[split])
    return {name: digest(P / 'official' / name)
            for name in ['model.py', 'data_config.py']}


@torch.inference_mode()
def run(split, mode='top1'):
    start = time.time()
    source_pin = capture(P / ('text-'+mode+'-full-v1'), split, __file__)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pins = protocol()
    words = json.loads((P / 'words.json').read_text())
    encoder = FrozenTextEncoder()
    selected = None
    if mode in ['anchor', 'denoise', 'contrast', 'pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
        if mode == 'anchor':
            from text_anchor import TextAnchor as Constructor
        elif mode == 'denoise':
            from text_denoise import TextDenoise as Constructor
        elif mode == 'centering':
            from text_centering import TextCentering as Constructor
        elif mode == 'shared':
            from text_shared import TextShared as Constructor
        elif mode == 'frequent':
            from text_frequent import TextFrequent as Constructor
        elif mode == 'rotationquery':
            from text_rotation_query import TextRotationQuery as Constructor
        elif mode == 'affine':
            from text_affine import TextAffine as Constructor
        elif mode == 'coordinates':
            from text_coordinates import TextCoordinates as Constructor
        elif mode == 'captionwords':
            from text_caption_words import TextCaptionWords as Constructor
        elif mode == 'localcontrast':
            from text_local_contrast import TextLocalContrast as Constructor
        elif mode in ['entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_entropy import TextEntropy as Constructor
        elif mode == 'commonjoint':
            from text_common_joint import TextCommonJoint as Constructor
        elif mode == 'synset':
            from text_synset import TextSynset as Constructor
        elif mode == 'commongeometry':
            from text_common_geometry import TextCommonGeometry as Constructor
        elif mode in ['commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_common_refined import TextCommonRefined as Constructor
        elif mode == 'common':
            from text_common import TextCommon as Constructor
        elif mode == 'coherent':
            from text_coherent import TextCoherent as Constructor
        elif mode == 'adaptive':
            from text_adaptive import TextAdaptive as Constructor
        elif mode in ['refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_refined import TextRefined as Constructor
        elif mode == 'targetfusion':
            from text_target_fusion import TextTargetFusion as Constructor
        elif mode in ['output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_output_wording import TextOutputWording as Constructor
        elif mode == 'target':
            from text_target_spectral import TextTargetSpectral as Constructor
        elif mode == 'softtoken':
            from text_softtoken import TextSoftToken as Constructor
        elif mode == 'nonnegative':
            from text_nonnegative import TextNonnegative as Constructor
        elif mode in ['fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_fusion import TextFusion as Constructor
        elif mode in ['spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            from text_spectral import TextSpectral as Constructor
        elif mode == 'joint':
            from text_joint import TextJoint as Constructor
        elif mode == 'lexicon':
            from text_lexicon import TextLexicon as Constructor
        elif mode == 'density':
            from text_density import TextDensity as Constructor
        elif mode == 'gloss':
            from text_gloss import TextGloss as Constructor
        elif mode == 'caption':
            from text_caption import TextCaption as Constructor
        elif mode == 'language':
            from text_language import TextLanguage as Constructor
        elif mode == 'posterior':
            from text_posterior import TextPosterior as Constructor
        elif mode == 'orthogonal':
            from text_orthogonal import TextOrthogonal as Constructor
        elif mode == 'centered':
            from text_centered_pursuit import TextCenteredPursuit as Constructor
        elif mode == 'pursuit':
            from text_pursuit import TextPursuit as Constructor
        else:
            from text_contrast import TextContrast as Constructor
        options = {}
        if mode in ['contrast', 'pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
            earlier = json.loads((P / 'denoise-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['source_rank'] = int(earlier['selected'].split('_')[1])
        if mode in ['pursuit', 'centered', 'orthogonal', 'posterior', 'language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
            earlier = json.loads((P / 'contrast-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['target_rank'] = int(earlier['selected'].split('_')[1])
        if mode in ['language', 'caption', 'gloss', 'density', 'lexicon', 'joint', 'spectral', 'fusion', 'nonnegative', 'softtoken', 'target', 'output', 'targetfusion', 'refined', 'adaptive', 'coherent', 'common', 'commonrefined', 'commongeometry', 'synset', 'commonjoint', 'entropy', 'localcontrast', 'captionwords', 'coordinates', 'affine', 'rotationquery', 'frequent', 'shared', 'centering']:
            earlier = json.loads((P / 'posterior-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['posterior_key'] = earlier['selected']
        if mode in ['spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'joint-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['geometry'] = earlier['selected']
        if mode in ['fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'spectral-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['spectral'] = earlier['selected']
        if mode in ['output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'target-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['target_choice'] = earlier['selected']
        if mode in ['refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'targetfusion-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['fusion'] = earlier['selected']
        if mode in ['commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'common-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['minimum'] = int(earlier['selected'].split('_')[1])
        if mode in ['entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']:
            earlier = json.loads((P / 'commongeometry-seen-v1/selection.json').read_text())
            assert earlier['unseen_metrics_used'] is False
            options['common_geometry'] = earlier['selected']
        method = Constructor(encoder, words, **options)
        selection = json.loads((P / (mode+'-seen-v1') / 'selection.json').read_text())
        assert selection['unseen_metrics_used'] is False
        selected = selection['selected']
        if mode == 'softtoken':method.selected_name=selected
    else:
        assert mode == 'top1'
        method = TextTop1(encoder, words)
    queries, gallery, qlabels, glabels, coverage = load_split(split)
    original_gallery = gallery.clone()
    audit = method.audit(queries)
    text_queries, ids = method.encode(queries)
    if selected:
        text_queries = method.encode_selected(queries,selected) if mode in ['joint','nonnegative'] else method.variants(queries)[selected]
        separate = torch.cat([(method.encode_selected(q[None],selected) if mode in ['joint','nonnegative'] else method.variants(q[None])[selected]) for q in queries[:17]])
        assert torch.allclose(text_queries[:17], separate, atol=1e-6, rtol=1e-6)
        reverse = (method.encode_selected(queries[:17].flip(0),selected) if mode in ['joint','nonnegative'] else method.variants(queries[:17].flip(0))[selected]).flip(0)
        assert torch.allclose(text_queries[:17], reverse, atol=1e-6, rtol=1e-6)
    print('FULL_EVAL', split, len(queries), len(gallery), flush=True)
    ap, precision, map_k, p_k = _retrieval_metrics(
        text_queries, gallery, qlabels, glabels, split)
    assert torch.equal(gallery, original_gallery)
    encoder.verify()
    out = P / ('text-'+mode+'-full-v1' if selected else 'text-top1-full-v1')
    out.mkdir(exist_ok=True)
    torch.save({'text_queries': text_queries.cpu(), 'baseline_word_ids': ids.cpu()},
               out / (split + '-queries.pt'))
    result = dict(method=selected or 'TextTop1', split=split, queries=len(queries),
        gallery=len(gallery), mAP=float(ap), precision=float(precision),
        map_k=map_k, p_k=p_k, full_benchmark=True, official_evaluator=True,
        protocol_sha256=pins, source_bundle_sha256=source_pin, checkpoint_parameter_sha256=EXPECTED,
        vocabulary_sha256=digest(P / 'words.json'), words=len(words),
        source_template=method.templates[selected] if mode=='language' else 'a sketch of a {word}.',
        target_template=method.templates[selected] if mode=='output' else 'a photo of a {word}.', audit=audit,
        gallery_unchanged=True, gradient=False, training=False, coverage=coverage,
        method_options=options if selected else {},
        public_lexicon_sha256=getattr(method,'lexicon_sha256',None),
        public_lexicon_size=getattr(method,'lexicon_size',None),
        augmentation=False, prompt_ensemble=False, seconds=time.time()-start)
    (out / (split + '.json')).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'top1')
