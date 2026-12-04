"""Exact weighted comparisons within the same unordered pair of public nouns."""
import numpy as np


def evaluate_pairs(key, score, first_better, weight):
    # Sort by noun pair and then by score. Equal scores must cross a threshold together.
    order = np.lexsort((score, key))
    key, score = key[order], score[order]
    y, weight = first_better[order], weight[order]
    assert np.isfinite(score).all() and np.all(weight > 0)
    start = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (score[1:] != score[:-1])])
    pair_id = key[start]
    pos = np.add.reduceat(weight * y, start)
    neg = np.add.reduceat(weight * ~y, start)
    first = np.flatnonzero(np.r_[True, pair_id[1:] != pair_id[:-1]])
    positive, negative = np.add.reduceat(pos, first), np.add.reduceat(neg, first)
    def grouped_cumsum(x):
        cumulative = np.empty_like(x)
        for start, end in zip(first, np.r_[first[1:], len(x)]):
            np.cumsum(x[start:end], out=cumulative[start:end])
        return cumulative
    # Each positive mass compares with all strictly lower negatives and half its tied negatives.
    concordant = np.add.reduceat(pos * (grouped_cumsum(neg) - neg / 2), first)
    mixed = (positive > 0) & (negative > 0)
    ambiguity = np.minimum(positive, negative)
    pos_neg = positive[mixed] * negative[mixed]
    auc = concordant[mixed] / pos_neg
    assert mixed.any() and np.all((auc > -1e-6) & (auc < 1 + 1e-6))
    # An increasing threshold changes the prediction for each crossed bin from first to second.
    gain = np.maximum(0., np.maximum.reduceat(grouped_cumsum(neg - pos), first))
    ceiling = positive + gain
    static = np.maximum(positive, negative)
    assert np.all(ceiling >= static - 1e-8)
    total = weight.sum()
    correct_sign = np.where(score > 0, y.astype(float), np.where(score < 0, (~y).astype(float), .5))
    mixed_mass = positive[mixed] + negative[mixed]
    return dict(noun_pairs=len(positive), noun_pairs_with_preference_reversal=int(mixed.sum()),
                query_weight_mass=float(total), share_of_weight_in_reversing_pairs=float(mixed_mass.sum()/total),
                best_static_choice_agreement=float(static.sum()/total),
                observed_sign_agreement=float(weight @ correct_sign / total),
                threshold_oracle_agreement=float(ceiling.sum()/total),
                threshold_oracle_on_reversals=float(ceiling[mixed].sum()/mixed_mass.sum()),
                static_oracle_on_reversals=float(static[mixed].sum()/mixed_mass.sum()),
                within_pair_AUC_ambiguity_weighted=float(auc @ ambiguity[mixed] / ambiguity[mixed].sum()),
                within_pair_AUC_by_cross_comparisons=float(concordant[mixed].sum()/pos_neg.sum()),
                within_pair_AUC_unweighted=float(auc.mean()))
