"""Additional comparisons after the aggregate bypass effect was seen. Not selection criteria."""

import numpy as np

from experiments.ext1_visual_error_audit.bypass_report import collect
from experiments.ext1_visual_error_audit.direction_report import interval, resample
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    data, c = collect()
    normal, both, photo, sketch = [
        100 * data[k][:, 0] for k in ("11", "01", "photo", "sketch")
    ]
    d = np.column_stack(
        [photo - normal, sketch - normal, photo - sketch, both - normal]
    )
    draws = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    values = resample(d, c, np.ones(len(c)), draws)
    bounds = interval(values, 4)
    classes = np.zeros((25, d.shape[1]))
    np.add.at(classes, c, d)
    classes /= np.bincount(c)[:, None]
    np.testing.assert_allclose(classes[:, 0] - classes[:, 1], classes[:, 2], atol=1e-10)
    rows = []
    for j, k in enumerate(("photo", "sketch", "photo_minus_sketch", "both")):
        row = [k, values[0, j], *bounds[j], int((classes[:, j] > 0).sum())]
        print(k, np.round(row[1:], 6))
        rows.append(row)
    save("bypass-domains", "comparison mean low_bonf4 high_bonf4 wins", rows)
    save(
        "bypass-classes",
        "class_index count photo sketch photo_minus_sketch both",
        [[i, n, *classes[i]] for i, n in enumerate(np.bincount(c))],
    )
    return rows


if __name__ == "__main__":
    report()
