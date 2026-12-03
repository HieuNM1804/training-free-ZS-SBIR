"""Update group membership within one sketch scope while preserving its total mass."""
import torch

from scope import match


def scope_mass_components(query):
    anchors, detail, _ = query['fixed']
    updated, updated_detail, updated_words = query['marginal']
    generic = anchors - detail.double()
    candidate_generic = updated - updated_detail.double()
    generic_scale = generic.sum(-1, keepdim=True) / candidate_generic.sum(-1, keepdim=True)
    detail_scale = detail.double().sum(-1, keepdim=True) / updated_detail.double().sum(-1, keepdim=True)
    return (candidate_generic * generic_scale, updated_detail * detail_scale.float(),
            updated_words * detail_scale.float())


def scope_mass_scores(query, gallery):
    anchors, detail, words = query['fixed']
    updated_generic, updated_detail, updated_words = scope_mass_components(query)
    fixed_photo = gallery['fixed'][0]
    expanded_photo, photo_detail, photo_words = gallery['marginal']
    generic_score = (anchors - detail.double()) @ fixed_photo.T
    new_generic_score = updated_generic @ fixed_photo.T
    old_detail_score = match(detail.double() @ expanded_photo.T, detail, photo_detail, words, photo_words)
    new_detail_score = match(updated_detail.double() @ expanded_photo.T, updated_detail, photo_detail,
                             updated_words, photo_words)
    return dict(reassign_detail=generic_score + new_detail_score,
                reassign_generic=new_generic_score + old_detail_score,
                reassign_both=new_generic_score + new_detail_score)


def check_scope_mass(query, components):
    anchors, detail, _ = query['fixed']
    raw_generic_mass = (anchors - detail.double()).sum(-1)
    raw_detail_mass = detail.double().sum(-1)
    generic, specific, _ = components
    error = float(torch.maximum((generic.sum(-1) - raw_generic_mass).abs(),
                                (specific.double().sum(-1) - raw_detail_mass).abs()).max())
    assert error < 2e-7
    return error
