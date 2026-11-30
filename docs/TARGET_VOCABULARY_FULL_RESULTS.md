# Full confirmation with authorized target class names

One fixed configuration exceeds the numerical target on all three benchmarks: augmented vocabulary plus donor64 gives84.404/77.509/82.268. This is a low-novelty baseline with additional class-name information, not the requested independent methodological contribution. The user explicitly authorized all unseen images and labels on01/12/2026. This run uses the class list in construction; instance labels enter only evaluation and retrospective analysis.

| Fixed configuration, all queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Original601-word semantic | 75.342 | 72.687 | 73.459 |
| Original + donor64 | 80.137 | 75.729 | 78.132 |
| Add missing target names | 81.142 | 75.014 | 78.580 |
| Add missing target names + donor64 | **84.404** | **77.509** | **82.268** |
| Target names only | 85.203 | 75.516 | 83.271 |
| Target names only + donor64 | 85.805 | 75.631 | 83.595 |
| Add matched random names | 75.322 | 72.678 | 73.421 |
| Add matched random names + donor64 | 80.122 | 75.706 | 78.110 |

There are14,179/12,694/2,130 queries and17,100/12,552/27,262 gallery samples. Ext1/TU use full AP; Ext2 uses the established AP@200 convention. No configuration is selected separately per dataset.

Augmented vocabulary plus donor64 gains9.062/4.822/8.809 mAP points versus the original semantic baseline. Class-bootstrap95% intervals are[4.073,15.169], [1.520,9.532], [5.044,13.728]; improved-class counts are25/25,16/21,29/30. This comparison includes both additional vocabulary information and donor pooling. It is not a causal estimate of a new cross-domain mechanism.

Vocabulary alone especially helps the classes whose names were absent. Within those classes its gains are19.389/6.022/8.284 points, versus0.525/0.478/1.988 for already represented classes. Random additions have negligible effects. The full per-class analysis and donor interactions are preserved; these observations support a vocabulary bottleneck but do not establish novelty.

The factorial interaction AP(augmented+donor)-AP(augmented)-AP(donor)+AP(baseline) is -1.533/-0.547/-0.985 points. Class-bootstrap95% intervals are[-3.287,-0.310], [-1.567,0.279], [-2.159,-0.190]. The combined method is useful, but these results do not support a positive synergistic interaction or two independently novel contributions. They are consistent with partially overlapping gains. This is a paired empirical contrast, not a proof of a causal decomposition of errors.

The target class list is used as text input under the user's current research authorization. This input condition must be stated when comparing against a method that does not receive that list. The same unseen data have informed exploratory choices; these full-query results confirm the specified construction on those benchmarks, not an untouched validation set or a guarantee of transfer to a future benchmark. No labels are used to directly rank same-class gallery instances in this construction.

All computation ran on offline Kaggle using frozen CLIP B/32, without gradients or training. Model hashes are unchanged; original full baseline and donor64 AP replay exactly. Independent AP error is at most2.99e-7 and precision error at most5.97e-8. The augmented-bank pilot subsets replay exactly. Target-only banks have small near-tie differences from the previous pilot, with maximum mean change0.000305 points; no claim of bitwise identity is made for them. Vocabulary content matches the old pilot exactly. An initial metadata assertion failed only because the description changed from diagnostic-only to explicitly-authorized; the final verifier records that change separately and keeps exact checks on computational fields.

[Protocol](TARGET_VOCABULARY_FULL_PROTOCOL.md) · [Verification](results/target-vocabulary-full/remote-snapshot/verification.json) · [Class effects and comparisons](results/target-vocabulary-full/remote-snapshot/analysis.json). Archive SHA-256: `d30ec6b2b275c30a0759c6d00ab74ad61195c878d59bf09544566a3df66a9671`. Source, all per-query AP, logs and reports are archived; large text banks stay on Kaggle with hashes. The numerical target is reached under this input protocol; the overall research objective remains incomplete because the required new method and novelty are not established.
