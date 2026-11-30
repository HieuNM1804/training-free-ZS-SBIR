# SCD naming-stage adaptation: results

This is a low-novelty prior-art control, not a new method or a complete SCD replication. It adapts the released cluster-naming stage to fixed gallery partitions and the public Open Images word bank. All computation ran on offline Kaggle, with no gradients, model fitting, k-means updates or parameter changes.

| Pilot 768; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| SCD unique naming | 81.484 | 72.970 | 76.719 |
| Independent most-voted name | 82.346 | 75.303 | 77.501 |
| Union of top-four names | 79.967 | 74.235 | 76.308 |

Gallery partitions contain 49 / 45 / 59 groups. Unique naming selects the same numbers of distinct words, whereas independent naming selects 43 / 38 / 49. Every unique assignment has positive vote count, so the loss is not explained by a zero-weight fallback. On all three benchmarks the unique naming constraint underperforms independent naming. This does not establish that the complete SCD algorithm fails on SBIR; its clustering and iterative image reassignment stages were deliberately excluded.

The useful control is independent name selection: +8.292 / +0.658 / +5.482 points relative to the pilot baseline. Ext-2 still has no meaningful improvement established. No full benchmark result is claimed, and the pilot must not be compared with the previously reported full-query baseline. Selecting a different naming control per benchmark would invalidate the common-method comparison.

The implementation executes the archived author assignment function on a fixture, using a scipy assignment compatibility shim. Its objective equals both exhaustive enumeration and the rectangular implementation (15 in all cases). Vote counts were independently enumerated. Baseline per-query AP replay is exact on all three benchmarks, and independent AP evaluation differs by at most 2.384e-7. Query identities, gallery labels and partition hashes match the frozen source. Per-class bootstrap uncertainty and all selected words are saved.

[Protocol](SCD_NAMING_PROTOCOL.md) · [verification](results/scd-naming/remote-snapshot/verification.json) · [implementation](../research/scd_naming/run.py). Archive SHA-256: `5411667a8b3d9bb8b26835bf0b3c67e636f6c91a9a5a081a7a1dc6f0082327fa`.

Primary source: [SCD author repository](https://github.com/Visual-AI/SCD). Archived main_unsup.py SHA-256: `8070d17d7409a2034c1ef31d0510504822ac34311279dbfb19725767a36044a5`; clip_lang_util.py SHA-256: `f0824d1e9e11bcc9e5b7ce5c047d986976eb43f221a3fb59fb3d9509261365f9`. The released defaults used here are 20 candidate names and four weighted candidates per group. The observed result is evidence about this partial adaptation, with no claim of novelty.