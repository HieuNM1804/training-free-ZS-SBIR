# Part-whole lexical substitution: insufficient support

This is a label-assisted diagnostic of the existing601-word top predictions, not retrieval mAP. All arithmetic and ontology traversal ran on offline Kaggle without gradients, fitting or new image encoding. WordNet relations were checked for inverse part-holonym consistency.

Under first-sense mapping, direct part relations identify zero sketch predictions on all three splits. Allowing depth-two parts inherited through depth-two ancestors yields20/0/0 sketch predictions and4/0/34 photo predictions on Ext1/Ext2/TU. This sparse coverage does not support part substitution as the principal error in these recorded lexical outputs.

The all-senses variant initially produces larger fractions, but many are literal class predictions counted through another sense: chicken as animal/meat, pear and pineapple as fruit/plant, or window and door as object/opening. These are ontology sense ambiguities, not verified sketch errors. A post-hypothesis sensitivity report removes only exact class-name matches, without pretending to disambiguate the remaining senses.

| All senses, inherited parts, after exact-name exclusion | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Sketch count | 172 | 15 | 3 |
| Sketch fraction | 1.213% | 0.118% | 0.141% |
| Photo count | 37 | 23 | 130 |
| Photo fraction | 0.216% | 0.183% | 0.477% |

Even those residual counts are not validated part predictions. For example, parrot has a human-imitator sense that inherits unrelated anatomical relations. No manual sense selection or class aliases are introduced to rescue coverage. This diagnostic cannot rule out part information in hidden CLIP states or concepts absent from the601-word bank; it only finds insufficient support in the specified lexical observations.

No part-based retrieval mechanism is selected. [Protocol](MERONYM_EMISSION_PROTOCOL.md) · [Primary report](results/meronym-emission/remote-snapshot/verification.json) · [Exact-name exclusion sensitivity](results/meronym-emission/nonself-sensitivity.json). The primary archive SHA-256 is `e4f8574a701f1f3315ba5a54542a4f27c2d05691dfa1771965a2a29971773210`. The separately computed sensitivity JSON has SHA-256 `be8c41ebbb98a03c00c46f5a45dab1339d663429e79b356550d60f3b02197b9a`; its source is retained in research/meronym_emission/nonself.py. All counts use14,179/12,694/2,130 queries and17,100/12,552/27,262 gallery samples.
