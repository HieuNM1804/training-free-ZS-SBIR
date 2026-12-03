"""Score local visual Gram matrices in fixed text coordinates."""
import torch
from torch.nn.functional import normalize


def word_coordinates(local, attention, text, scale):
    """Center each word's patch distribution at the image's native patch marginal."""
    log_word = (scale * (local.double() @ text.T)).log_softmax(-1)
    log_attention = attention.clamp_min(torch.finfo(attention.dtype).tiny).log()
    given_word = (log_word + log_attention[:, :, None]).softmax(1)
    return given_word - attention[:, :, None]


def geometry_scores(sketch_fields, photo_fields, sketch_words, photo_words, weights):
    """Contract the word-space Gram matrices through their smaller patch kernels."""
    root_weight = weights.sqrt()[:, None, :]
    left, right = sketch_words * root_weight, photo_words * root_weight
    left_similarity, right_similarity = left @ left.mT, right @ right.mT
    cross = left @ right.mT
    permuted_right = photo_words.roll(301, dims=-1) * root_weight
    perm_cross = left @ permuted_right.mT
    perm_norm = permuted_right @ permuted_right.mT

    def inner(a, b):
        return (a * b).sum((-2, -1))

    def contraction(a, b, alignment):
        return inner(a @ alignment, alignment @ b)

    def cosine(numerator, left_square, right_square):
        denom = (left_square.clamp_min(0) * right_square.clamp_min(0)).sqrt()
        return (numerator / denom.clamp_min(1e-30)).clamp(-1, 1)

    scores = {}
    for label, q, p in zip(('visible', 'null'), sketch_fields, photo_fields):
        q_gram, p_gram = q @ q.mT, p @ p.mT
        q2 = contraction(q_gram, q_gram, left_similarity)
        p2 = contraction(p_gram, p_gram, right_similarity)
        scores[f'{label}_gram'] = cosine(contraction(q_gram, p_gram, cross), q2, p2)
        if label == 'null':
            qdiag = (left * (q_gram @ left)).sum(1)
            pdiag = (right * (p_gram @ right)).sum(1)
            scores['null_diagonal'] = (normalize(qdiag, dim=-1) * normalize(pdiag, dim=-1)).sum(-1)
            scores['null_linear'] = cosine(inner(q @ p.mT, cross), inner(q_gram, left_similarity),
                                           inner(p_gram, right_similarity))
            p2_perm = contraction(p_gram, p_gram, perm_norm)
            scores['null_permuted'] = cosine(contraction(q_gram, p_gram, perm_cross), q2, p2_perm)
    return scores


def verify_scores(sketch_fields, photo_fields, sketch_words, photo_words, weights):
    root_weight = weights.sqrt()[:, :, None]
    value = geometry_scores(sketch_fields, photo_fields, sketch_words, photo_words, weights)

    def gram(fields, words):
        by_word = (words.mT * root_weight) @ fields
        return by_word @ by_word.mT

    def dot_gram(a, b):
        return (normalize(a.flatten(1), dim=-1) * normalize(b.flatten(1), dim=-1)).sum(-1)

    q_vis, q_null = [gram(f, sketch_words) for f in sketch_fields]
    p_vis, p_null = [gram(f, photo_words) for f in photo_fields]
    p_permuted = gram(photo_fields[1], photo_words.roll(301, dims=-1))
    d = (normalize(q_null.diagonal(dim1=-2, dim2=-1), dim=-1)
         * normalize(p_null.diagonal(dim1=-2, dim2=-1), dim=-1)).sum(-1)
    q_direct = (sketch_words.mT * root_weight) @ sketch_fields[1]
    p_direct = (photo_words.mT * root_weight) @ photo_fields[1]
    explicit = dict(visible_gram=dot_gram(q_vis, p_vis), null_gram=dot_gram(q_null, p_null), null_diagonal=d,
                    null_permuted=dot_gram(q_null, p_permuted), null_linear=dot_gram(q_direct, p_direct))
    checks = {name: float((v - value[name]).abs().max()) for name, v in explicit.items()}
    rotate = (photo_fields[0], photo_fields[1].roll(1, dims=-1))
    moved = geometry_scores(sketch_fields, rotate, sketch_words, photo_words, weights)
    checks['independent_rotation'] = float((moved['null_gram'] - value['null_gram']).abs().max())
    # Each word contrast has zero patch mass, so an independent affine translation cancels.
    moved = tuple(f + f[:, :1] for f in photo_fields)
    translated = geometry_scores(sketch_fields, moved, sketch_words, photo_words, weights)
    checks['independent_translation'] = float((translated['null_gram'] - value['null_gram']).abs().max())
    assert max(checks.values()) < 1e-8, checks
    return checks
