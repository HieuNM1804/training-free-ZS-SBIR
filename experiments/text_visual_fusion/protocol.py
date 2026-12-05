"""Predeclared candidate list, tie break, and post-selection controls."""

from tf_sbir.text_visual_fusion import VIEWS


SEEN_DIGEST = "e15de7567f30821aa5fccc257976fa6cb82048d790085da08e898902b89cc2b4"
REFERENCE_SHA = "ba204e4a4303d870e7a6e44e78fd69bf1a69ea303db8e6a5b4872e9470fc8b19"
SPLITS = ("sketchy_1", "sketchy_2", "tuberlin")
RULES = ("fixed25", "fixed50", "fixed75", "dispersion", "remainder50", "remainder_dispersion")


def arm(rule, view=None):
    return f"{view}--{rule}" if view else rule


def seen_arms():
    return (["text"] + [arm("visual", v) for v in VIEWS]
            + [arm(rule, v) for rule in RULES for v in VIEWS])


def select(metrics, mean_dispersion):
    # Insertion order resolves an exact tie after both metrics.
    def best(names):
        return max(names, key=lambda n: (metrics[n]["mAP_pct"], metrics[n]["precision_pct"]))

    hybrids = [arm(rule, v) for rule in RULES for v in VIEWS]
    primary = best(["text"] + hybrids)
    best_hybrid = best(hybrids)
    arm_by_view = {v: best([arm(rule, v) for rule in RULES]) for v in VIEWS}
    families = {"fixed": RULES[:3], "dispersion": ("dispersion",),
                "remainder": ("remainder50",), "remainder_dispersion": ("remainder_dispersion",)}
    arm_by_family = {family: best([arm(rule, v) for rule in rules for v in VIEWS])
                     for family, rules in families.items()}
    seen_adaptive = arm_by_family["dispersion"]
    seen_remainder = arm_by_family["remainder_dispersion"]
    mean_view = seen_adaptive.split("--")[0]
    rem_view = seen_remainder.split("--")[0]
    view, primary_rule = best_hybrid.split("--")
    # Direct same-view comparisons plus negative controls, fixed on seen.
    full = (["text"] + [arm("visual", v) for v in VIEWS] + [arm("fixed50", v) for v in VIEWS]
            + list(arm_by_view.values()) + list(arm_by_family.values())
            + [arm(r, view) for r in RULES]
            + [arm("seen_mean", mean_view), arm("remainder_seen_mean", rem_view),
               arm("offset_nouns", rem_view), arm("scramble_" + primary_rule, view), primary])
    return {"primary": primary, "best_hybrid": best_hybrid, "by_view": arm_by_view,
            "by_family": arm_by_family, "seen_mean_visual_weight": mean_dispersion,
            "full_arms": list(dict.fromkeys(full))}
