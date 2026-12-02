"""Descriptive diagnostics only, with covered-name denominators made explicit."""
import torch


def subset(values, mask):
    return values[mask].double().mean(0).tolist() if int(mask.sum()) else None


def summarize(evidence):
    result = {'conditions': {}, 'component_names': evidence['component_names'],
              'spatial_group_order': ['blank_patch', 'ink_patch', 'cls_self', 'affine_bias'],
              'token_statistic_order': ['mean_norm', 'maximum_norm', 'mean_hoyer', 'maximum_hoyer', 'fraction_hoyer_above_0.4'],
              'blank_fraction_mean': float(evidence['blank_fraction'].mean()),
              'token_statistics_mean': evidence['token_statistics'].double().mean(0).tolist()}
    for condition in ['sketch_prompt', 'photo_prompt']:
        row = evidence[condition]
        covered = row['covered']
        right = covered & row['final_correct']
        wrong = covered & ~row['final_correct']
        ever_right = (row['layer_rank'][:, :-1] == 0).any(-1)
        erased = wrong & ever_right
        report = dict(covered=int(covered.sum()), correct=int(right.sum()), incorrect=int(wrong.sum()),
                      final_top1_on_covered=subset(row['final_correct'].float(), covered),
                      final_top8_on_covered=subset(row['final_top8'].float(), covered),
                      layer_top1_on_covered=subset((row['layer_rank'] == 0).float(), covered),
                      layer_top8_on_covered=subset((row['layer_rank'] < 8).float(), covered),
                      final_wrong_but_earlier_right=int(erased.sum()),
                      fraction_wrong_with_earlier_correct=subset(ever_right.float(), wrong),
                      first_layer_correct_histogram=[int((covered & (row['layer_rank'][:, i] == 0) &
                          (row['layer_rank'][:, :i] != 0).all(-1)).sum()) for i in range(12)],
                      groups={})
        for name, mask in [('covered', covered), ('correct', right), ('incorrect', wrong), ('late_erased', erased)]:
            report['groups'][name] = dict(count=int(mask.sum()),
                margin=subset(row['final_margin'], mask),
                component_margin=subset(row['component_margin'], mask),
                spatial_margin=subset(row['spatial_margin'], mask),
                head_margin=subset(row['head_margin'], mask),
                blank_attention=subset(row['blank_attention'], mask),
                token_statistics=subset(evidence['token_statistics'], mask),
                blank_fraction=subset(evidence['blank_fraction'], mask))
        result['conditions'][condition] = report
    return result
