"""Condition photo group evidence on the granularity expressed by a sketch."""


def condition_on_sketch(query, gallery, scores):
    coarse, detail, _ = query['fixed']
    generic = coarse - detail.double()
    gallery_shift = gallery['marginal'][0] - gallery['fixed'][0]
    generic_shift = generic @ gallery_shift.T
    return {
        'conditional': scores['marginal_photo'] - generic_shift,
        'reversed': scores['fixed'] + generic_shift,
    }
