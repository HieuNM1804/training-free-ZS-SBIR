# Training-free zero-shot sketch-based image retrieval

## Verified single-prompt replay

The archived B1 bank uses `a sketch of a {t}.` and `a photo of a {t}.` Previous documentation gave the wrong templates. [Re-encoding all 601 names](docs/results/fixed-prefix-routing/README.md) identified both bank prompts and reproduced the stored B1 query geometry. We then rebuilt B1, patch votes and the conditional readout with the prescribed `a drawing of a {t}.` and `a photo of the {t}.` All original photo rows and all parameters were retained.

| mAP (%) with the prescribed prompts | Ext-1, all | Ext-2, top 200 | TU-Berlin, all | Mean |
|---|---:|---:|---:|---:|
| B1, k = 601, β = 30 | 68.803 | 69.727 | 69.996 | 69.509 |
| B1 with fixed patch filters and lexical agreement | 77.006 | 75.660 | 74.800 | 75.822 |
| With conditional name evidence | **77.040** | **75.735** | **74.836** | **75.870** |
| Gain over B1 | +8.237 | +6.008 | +4.840 | +6.362 |

The mean gain over B1 is 6.362 points, with a class bootstrap interval of 4.374 to 8.377. The conditional step alone adds 0.048 points (−0.029 to 0.136). TU falls 0.164 points short of 75. Complete misses change by −31 / +38 / +30 compared with B1. [Reproduction and caveats](docs/results/fixed-prefix-routing/README.md) · [Paired comparisons](docs/results/fixed-prefix-routing/paired.csv) · [Causal text-prefix analysis](docs/results/fixed-prefix-routing/paths.md) · [Lock before transfer](docs/results/fixed-prefix-routing/results/prompt-lock.json)

[Stronger controls and novelty audit](docs/results/fixed-prefix-routing/contrasts.md) use the same single prompt per domain throughout. B1 times native lexical agreement reaches 73.502 without seen references. The full system gains 2.368 points (simultaneous 95% interval 0.252 to 4.484) over this stronger control. Substituting the fixed visual read adds 0.513 (0.082 to 0.945) to the preceding read. These five comparisons account for shared Sketchy categories, with no correction for the larger history of method selection. [Contrast table](docs/results/fixed-prefix-routing/contrasts.csv) · [Figure](docs/results/fixed-prefix-routing/contrasts.png)

## Original galleries with the archived B1 bank

[Research report in Vietnamese](docs/SBIR_DOMAIN_GAP_VI.md) covers the measured domain gaps, the role of LayerNorm in asymmetric structural retrieval, failure cases of lexical agreement, comparisons with prior work, and the limits of the present validation.

The frozen CLIP ViT-B/32 study compares each sketch with photos encoded independently. It uses one input per image, a public 601-word dictionary and a fixed bank of 4,096 unlabeled seen photos. It retains every official photo row, including byte-identical files. [Locked method, pixel API and limitations in Vietnamese](docs/results/static-patch-read/README.md) · [Paired comparisons](docs/results/static-patch-read/comparison.csv)

| mAP (%) | Sketchy Ext-1, all | Sketchy Ext-2, top 200 | TU-Berlin, all |
|---|---:|---:|---:|
| Historical B1, k = 8 | 66.652 | 68.443 | 68.066 |
| B1 selected on Sketchy, k = 601 | 68.460 | 69.887 | 69.852 |
| B1 multiplied by native lexical agreement | 74.322 | 71.549 | 74.154 |
| Local lexical agreement with B1 and visual evidence | 76.348 | 75.121 | 74.689 |
| Withholding the preceding patch read on the visual path | 76.455 | 75.184 | 75.218 |
| Fixed spatial filters on the 49 final patches | 76.964 | 75.498 | 75.216 |
| Structural evidence for lexical agreement | 76.957 | 75.522 | 75.227 |
| Conditional evidence from the other names | **76.999** | **75.575** | **75.278** |

[Conditional word evidence](docs/results/conditional-name-residual/README.md) averages **75.950**, up **6.551** points over strong B1. For each shared word, the remaining name probabilities are renormalized. Their square roots are compared after excluding the constant direction and two prompt similarity profiles for that word. A [paired pixel replay](docs/results/conditional-name-residual/comparison.csv) places the incremental effect at +0.057 over the fixed filters and +0.048 over the structural extension. All split-wise 95% class bootstrap intervals for those AP differences include zero. The unprojected conditional control scores higher category mAP on both Sketchy splits. The proposed intervention improves within-class source wins over fixed filters by 0.265 / 0.182 percentage points. It finds 443 / 505 source photos in the global top ten, below the structural extension. [Frozen configuration](docs/results/conditional-name-residual/results/transfer-lock.json) · [Inference code](tf_sbir/conditional_name_retrieval.py)

[Sampling classes jointly across Sketchy](docs/results/conditional-name-residual/sensitivity.csv) gives a 95% interval of 4.679 to 8.420 points for the three-protocol mAP improvement over B1, and −0.029 to 0.162 over fixed filters. These are exploratory comparisons conditional on the observed galleries, with no correction for method selection.

The [structural extension](docs/results/structure-conditioned-agreement/README.md) averages **75.902** over three protocols with different AP cutoffs. It gains 6.502 points over the stronger B1. The change from fixed filters alone is only +0.009 on average, with class bootstrap intervals spanning zero on all three protocols. On Sketchy, the number of queries with the source photo in the global top ten increases from 417 / 494 to 604 / 646. A simpler Gaussian product retrieves more source photos, 1,186 / 1,114, at slightly lower category mAP. This conflict matters for interpreting the benchmark. [Pre-transfer lock](docs/results/structure-conditioned-agreement/results/posterior-transfer-lock.json) · [One-pass API](tf_sbir/structure_conditioned_retrieval.py)

The fixed read without the structural extension also uses one configuration across all three protocols. Its unweighted mean is **75.893**, up 6.493 points over the selected B1 and 2.551 over B1 times native word agreement. The new visual read alone adds 0.507 points over the [local control](docs/results/local-lexical-agreement/README.md) and 0.274 over the [previous lock](docs/results/early-write-ablation/README.md) in paired pixel replays. The fixed read and the preceding lock are essentially tied on TU. The full method also has more queries with zero hits in the precision window than B1 on all three datasets. The configuration was [locked on Sketchy](docs/results/static-patch-read/results/transfer-lock.json) before repeated transfer to TU-Berlin. All three datasets have appeared in prior work here.

[Source ranks and overlap between splits](docs/results/redistribution-text-transfer/rank-audit.md) report an important qualification. The locked method reaches 74.194 against 69.235 for B1 on queries from the 17 classes unique to Ext-2, still using the full official gallery. The source photo enters the global top ten more often, yet loses more same-class comparisons on average.

[Tracking individual source pairs](docs/results/cls-ranking-mechanism/README.md) shows that 95.73% and 96.07% of the newly recovered pairs already had the correct one-to-one assignment before fixing the last CLS query after attention redistribution. [Changing query separation](docs/results/paired-angle-factors/README.md) can increase both correct and reversed independent choices. [Score and rank representations](docs/results/ordinal-pair-geometry/README.md) test the limits of this explanation. [Exchanging word identities and the sorted probability profile](docs/results/word-order-transfer/README.md) separates two causes of lexical failure.

[Separating word identity and concentration](docs/results/lexical-order-ceiling/README.md) reduces zero-hit failure counts by 146 / 111 when the concentration factor is removed. The same intervention costs 1.320 mAP on Ext-2.

[Intervening on the spatial variation in attention](docs/results/photo-context-origin/README.md) produces a strong asymmetry. With the other domain at the unmodified eighth block, restoring variation in photos improves within-class source wins by 11.581 / 10.581 percentage points. Restoring it in sketches changes the same rates by −0.059 / −0.577. The difference is positive in all 25 and 21 classes. Class mAP shows a much weaker effect.

[Input normalization and sketch contrast](docs/results/sketch-contrast-transport/README.md) trace one spatial direction through the first eight blocks and the last attention read. Keeping more of the original layout can damage category retrieval. Changing token channels while preserving all token dot products can also change the final ranking.

[Constraining the final query](docs/results/contrast-query-constraint/README.md) recovers 84% / 93% of the observed visual AP improvement in the pilot with about 1% of the squared query movement. Matching the first principal component reproduces most of that effect. A single shift shared across sketches, measured on the seen photos, accounts for 1.643 / 2.490 points of the 1.708 / 2.502 visual AP improvement when averaged over both intervention orders. Simply replacing each query with the mean seen query gives little gain. [Allowing words to prefer different input contrasts](docs/results/contrast-lexical-support/README.md) explains part of the local variation but fails to improve combined mAP. Both pilots stop before transfer.

[Equivalent forms of the frozen attention layer](docs/results/value-origin-invariance/README.md) preserve Q, K and V while changing the auxiliary readout. The visual AP gain from fixing the sketch query is positive across five controls, yet varies from 1.831 to 3.271 points on Ext-2. Both proposed invariant alternatives fail to improve mean combined AP.

[Common shift versus image-specific keys](docs/results/query-key-dependence/README.md) shows gains from both a fixed spatial pattern and the part that varies with each image's keys. [Transferring the latter to the word distribution](docs/results/lexical-key-response/README.md) reduces combined mAP in both pilots.

[Revisiting pivotal words](docs/results/withheld-word-context/README.md) identifies a confound in the matched-odds comparison. Almost all opposite roles for the same word involve different classes. Given a pivotal event and its true class, checking the photo column alone predicts the role at 95.15% / 96.58% balanced accuracy. This label-dependent diagnostic cannot be used for retrieval. [Choosing between candidate words with seen photos](docs/results/visual-word-choice/README.md) favors both helpful and harmful words.

[Acting on disagreements between visual and lexical evidence](docs/results/word-disagreement/README.md) increases pilot mAP by 0.050 / 0.231 points and reduces the total number of misses by six. A shuffled control scores higher on average. The AP@200 denominator reduces the gain by 0.125 points. The proposed change was excluded from transfer.

[Swapping two source photos](docs/results/residual-word-evidence/README.md) separates an assignment benefit from a tendency for two sketches to prefer the same photo. When all four matches share the strongest noun, removing the permutation expectation improves individual decisions by 3.05 / 3.31 percentage points. The joint assignment changes by +0.05 / −0.35. These diagnostics use labels only after scoring. [Step-by-step effects](docs/results/residual-word-evidence/exchange.png)

An [offset estimated separately for each word](docs/results/conditional-photo-offset/README.md) improved the reference calibration and the mean probability of beating a photo in the same class. Both pilot versions failed the predeclared mAP condition and were excluded from transfer.

The [static read](tf_sbir/static_patch_read.py) combines the checkpoint's initial class token and final query/key projections into 12 fixed filters. They select different patch locations in each image without using the final class token in that read. [Spatial order and concentration](docs/results/static-patch-order/README.md) both contribute. [Shifting all keys](docs/results/key-origin-controls/README.md) reverses the correlation with key norm without changing attention. [Removing all seen references and using original word overlap](docs/results/reference-free-read/README.md) gives 76.069 and 72.426 on Sketchy. [Four-factor ablation](docs/results/static-score-attribution/README.md) distinguishes reference normalization from lexical changes.

[Keeping the local lexical read without any anchors](docs/results/local-without-anchors/README.md) yields 76.755 and 74.479 on full Sketchy. The latter falls below the predeclared threshold for transfer. [A log-space check](docs/results/lexical-numerics/README.md) found no missing lexical probability mass on the 29,003 sketches.

The [paired spatial audit](docs/results/paired-patch-support/README.md) shows that stronger correspondence with the strokes in a sketch can also raise similarity to other photos of its class. [Exchanging ring masses](docs/results/static-spatial-bias/README.md) and [testing a fixed location effect](docs/results/spatial-prior-test/README.md) attribute 1.366 and 1.691 visual mAP points to a shared radial preference on the two pilot panels. [Comparing redraws of the same object](docs/results/sketch-centering/README.md) separates spatial extent from distance to the center.

In the [sketch-only intervention](docs/results/sketch-only-spatial/README.md) the common radial map improves class retrieval, while the dependence on sketch extent remains mainly in the residual. A [direct replication of CLS attention redistribution](docs/results/cls-redistribution-control/README.md) on full Sketchy separates a previously published step from changing the query. After redistribution, fixing the query adds 11.101 and 7.023 points to raw CLS image retrieval. [Self-message deletion alone](docs/results/redistribution-paths/README.md) increases the centroid distance even as retrieval improves. [Using the modified CLS in the dictionary path](docs/results/redistribution-text-transfer/README.md) fails to transfer the large visual gain to lexical retrieval on the pilot. These controls leave the locked method unchanged.

The simpler lexical multiplier raises mAP on all three datasets but also [increases the number of queries with no correct photo in the top K](docs/results/lexical-miss-channel/README.md). [Within-class assignment tests on Sketchy](docs/results/photo-error-coupling/README.md) isolate a tradeoff. Breaking the association between the two scores on wrong-class photos improves the hit rate by 0.77 and 0.48 percentage points. Doing so on correct-class photos costs 1.85 and 2.62 points. These diagnostics use labels only after scoring.

- [How the sketch–photo gap affects rankings through all 12 blocks](docs/results/paired-domain-geometry/README.md). A query-independent preference accounts for 77.89% and 73.87% of squared pairwise photo margins under native CLIP, falling to 6.44% and 4.78% with B1. Replacing the direct photo MLP contributions improves visual retrieval while reducing pilot B1 mAP.
- [Why the gap grows when each patch counts equally](docs/results/patch-input-domain/README.md). The gap in the spatially constant component is 2.70 and 2.26 percentage points when weighted by energy, rising to 41.60 and 40.32 points with equal patch weights. Removing its first attention update on sketches shrinks the centroid gap but reduces pilot visual mAP by 4.17 and 3.62 points.
- [Which patch relations survive a new drawing of the same object](docs/results/patch-relation-geometry/README.md). A one-pass structural variant raises full-gallery source-photo recall at 10 from 2.74% to 7.52% and from 3.44% to 7.81% on Sketchy. The change to other candidates' ranks costs category mAP on Ext-1. The report includes the two-order attribution and pixel replays.
- [Which side benefits from depth](docs/results/relation-origin/README.md). Comparing the sketch before the first block with the photo after block 8 retrieves the source in the top ten for 676 and 769 queries. Reversing the two depths yields 99 and 126. A one-pass API and a pixel replay separate structural retrieval from its combination with the semantic score.
- [How a single LayerNorm multiplier per patch retains most of that signal](docs/results/depth-asymmetry-controls/README.md), [what an angular density predicts](docs/results/directional-sketch-law/README.md) and [how much comes from center bias](docs/results/radial-structure-bias/README.md).
- [Why a contrast direction loses the source photo without coordinate correspondence](docs/results/patch-contrast-subspace/README.md). A scrambled sketch control finds more source photos. [Projecting out the sketch covariance](docs/results/conditional-contrast-geometry/README.md) reduces the shared preference but hurts top-one category accuracy.
- [Which word contributions cause new complete misses](docs/results/lexical-rank-decomposition/README.md) and [how restricting changes in patch support affects hits and category AP](docs/results/location-change-evidence/README.md).
- [Removing one word across all candidates](docs/results/single-word-fragility/README.md). Among 551 and 461 recoverable misses of the local method, 494 and 384 have just one effective deletion. Removing the top sketch word loses more hits than it recovers. The upper bound uses relevance labels.
- [Can fixed photo pairs predict harmful words?](docs/results/word-competition-reference/README.md) The pilot finds no improvement over shuffled geometry. [Matching opposite word roles at the same sketch log odds](docs/results/word-role-trajectory/README.md) distinguishes variation between drawings from the class-dependent gap in the original photos.
- [Two successive patch transmissions into CLS](docs/results/successive-patch-writes/README.md). Block 11 has a large additive contribution but a small effect when withheld in isolation. [Decomposing the interaction](docs/results/patch-write-compensation/README.md) separates recalculation of attention, MLP and both final normalization factors. [The attention response alone](docs/results/conditional-patch-response/README.md) has high class-level correlation but weak individual retrieval.
- [Withholding the preceding patch message only in the visual path](docs/results/early-write-ablation/README.md) improves image-only mAP outside the pilot by 2.425 and 1.249 points over the matched projection. [Separating patch mass, logit scale and direction](docs/results/last-query-geometry/README.md) shows that the top patch changes more often in photos than in sketches.
- [Changing sketches, photos and the reference frame separately](docs/results/query-domain-intervention/README.md) locates most of the image-only gain on the photo side. [Applying the same query change to photo words](docs/results/photo-word-intervention/README.md) hurts both pilot mAPs. [A spelling audit](docs/results/early-write-ablation/vocabulary.csv) reports every category after scoring with the unchanged 601 words.
- [Tracking every correct–incorrect photo pair on the pilot](docs/results/lexical-visual-crossings/README.md) shows that roughly two thirds of the pairs fixed by the new geometry are already ranked correctly after applying word agreement to the old geometry.
- [Changing the shared and individual parts of the last query](docs/results/last-query-specificity/README.md) and [keeping the angle but changing the direction](docs/results/centered-query-controls/README.md) show that a common displacement alone cannot account for the gain. Using an earlier CLS is also effective.
- [Testing all 23 CLS states](docs/results/query-depth-timing/README.md) shows a decline after the last MLP before the readout. [Factoring a constant query](docs/results/initial-query-controls/README.md) distinguishes the learned token from two bias terms. Redistributing the same attention weights to the wrong patches sharply lowers visual retrieval performance.
- [Exchanging the mean and residual spatial logits of 12 heads](docs/results/head-map-sharing/README.md) attributes 2.525 and 2.044 visual mAP points to changes in the common map on the two pilot panels.
- [Why a 23% larger lexical margin barely changes mAP](docs/results/word-layout-evidence/README.md). A four-factor decomposition attributes about 86% of the increase to a positive scale shared by all candidates for a query. This alone leaves exact ranks unchanged.
- [How much a rare structural match counts](docs/results/structural-rank-evidence/README.md). Using the rank of structural evidence against a fixed seen reference bank reduces the category mAP loss. Fewer queries retain the exact source photo in the top ten than with the Gaussian score.
- [How a hidden change reaches the final MLP, with 35 ablations and a pixel replay](docs/results/layernorm-fiber/README.md)
- [Separating gallery changes from different AP cutoffs](docs/results/shared-query-distractors/README.md)
- [Testing word support for saturation](docs/results/word-support-saturation/README.md) and [checking apparent factor interactions under sign reversal](docs/results/patch-competition-attribution/README.md)
- [Predicting a held-out attention head](docs/results/held-head-prediction/README.md) and [testing how much support survives head assignment](docs/results/conditional-head-support/README.md)
- [Uniform and selective attention](docs/results/attention-specific-reflection/README.md), [penultimate block controls](docs/results/penultimate-cls-mediation/README.md) and [mean shifts against per-image responses](docs/results/centered-mlp-response/README.md)

[Balancing both source roles](docs/results/conditional-name-residual/direction.md) reverses a misleading comparison among the hardest same-class opponents with source drawings. Relative to unconditioned root overlap, projected evidence changes from losing by 17.73 / 7.09 percentage points to winning by 2.54 / 3.24. The two-direction check is an evaluation diagnostic. All retrieval scores still use independent sketches.

[Decomposing lexical concentration](docs/results/name-concentration-origin/README.md) finds that sketch and photo naming distributions become less alike under the fixed reader. Moving only sketch logit spread from native CLIP to the locked value improves precision near the top while reducing the contribution of later ranks to full AP. The official effect is +0.121 points on Ext-1 and +1.713 on Ext-2. Among 2,231 shared queries, 1.766 of the 1.776-point difference comes from the AP cutoff under a two-order decomposition. Only four classes overlap. [Factor comparison](docs/results/name-concentration-origin/factors.png)

[Which photos get picked repeatedly?](docs/results/photo-preference-depth/README.md) compares class-conditional top tens across 8.03M / 7.69M ordered pairs of sketches drawn from different source photos. Native image cosine and word agreement both repeat photos frequently, but their **cross** overlap above chance is only 0.015 / 0.005 on a scale with 1 for identical untied lists. Agreement between the intermediate image readout and the locked ranking first stays above half its final value at attention 7. The selected photos show a marked shift in name concentration at attention 12. [Depth profiles](docs/results/photo-preference-depth/depth.png)

[Routing the final photo patch message](docs/results/photo-preference-depth/paths.md) only in the photo lexical path adds 3.785 / 2.816 AP points over blocking both routes, with the rest of the locked score intact. Repeated selection falls by 0.122 / 0.100 despite more concentrated word probabilities in the selected photos. The direction of the average within-class source win change differs across splits. The [shared confidence profile](docs/results/reference-rank-spectrum/README.md) and [transport of uncertainty over prefix lengths](docs/results/prefix-mass-transport/README.md) both fail their pilot criteria. These are explanatory interventions and failed candidates. The transferred scores above are unchanged.

[Which photo patches support the winning word?](docs/results/sketched-word-switch/README.md) The last attention write switches the top noun in 8,786 / 7,010 photos. Across different source drawings of the same class, positions supporting the switch align better with the actual sketch. Across two redraws of the same photo, this only predicts the direction of the sketch logit change in 51.51% / 50.76% of pairs, with intervals including chance. An [orthogonal control](docs/results/sketched-word-switch/plane.md) reverses the localization advantage while preserving all image logits at both endpoints and all inner products between patch contributions.

[Spatial specificity audit](docs/results/sketched-word-switch/spatial.md) Three word-independent maps with word-dependent coefficients retain 76.8% / 79.9% of the off-plane localization advantage. Removing them reduces accuracy when matching each word switch to its own source from 56.17% / 56.55% to 51.75% / 51.04%. Results depend on class weighting. [Figure](docs/results/sketched-word-switch/specificity.png)


[Word and spatial agreement](docs/results/word-spatial-agreement/condition.md) Joint word and layout agreement raises global top-ten source hits from 417 / 494 to **730 / 678** on full Sketchy, while reducing category mAP by 0.210 / 0.016. Averaging both intervention orders attributes 87.25% / 88.22% of the within-class win-rate gain to the layout term shared across words. Updating the photo word probabilities conditional on spatial evidence reaches **77.021 / 75.512** mAP. This falls 0.020 points below the earlier conditional-name method on average, so the candidate did not proceed to TU. [Changing which word distribution receives the same observation](docs/results/word-spatial-agreement/side.md) improves within-class ranking on the pilot at a cost in category mAP.

[Crossing the readout and the image](docs/results/spatial-evidence-crossover/README.md) accounts for 67.1% / 62.7% of the observed Gini gap and 89.5% / 81.0% of the paired difference in posterior total variation through the readout term. With the same native photo prompt, sketches still have higher Gini impurity. [Swapping word order and sorted probabilities](docs/results/spatial-evidence-crossover/rank.md) shows that changing the latter contributes 9.809 / 9.827 percentage points to the within-class source-win gap on the asymmetric heads. [Removing the word direction](docs/results/spatial-evidence-crossover/parts.md) wins against 70.661% / 69.706% of the other source photos. This three-dimensional projection finds fewer sources in the global top ten than the earlier block 0 to 8 relation.

[Angular controls](docs/results/conditional-spatial-axis/README.md) Of 63 newly retrieved sources in two pilots, 57 are also retrieved by a shared spatial reward with no sketch-name dependence in the reward term. [Preserving photo mass](docs/results/conditional-spatial-axis/vote.md) costs two source hits overall versus the fixed read. Neither candidate qualified for a full run. [Analytic nulls](docs/results/conditional-spatial-axis/null.md) isolate how dictionary covariance and the pre-write reference point affect the angular distribution after word reassignment. [Paired results figure](docs/results/conditional-spatial-axis/spatial-controls.png)

[Endpoint-preserving rotations](docs/results/endpoint-rotation-average/README.md) leave the two global CLIP outputs and all patch contribution dot products unchanged. Subtracting the analytic rotation mean improves within-class source wins by 0.650 / 1.301 percentage points on the pilot, while AP falls by 0.057 / 0.093. [Exchanging the sketch layout or name distribution](docs/results/endpoint-rotation-average/donors.md) separates sensitivity to changes of object within a class from changes of class. [Matched source pairs](docs/results/endpoint-rotation-average/pairs.md) provide little evidence that the layout needs the exact name distribution of its own redraw.

![Channel swaps on Sketchy](docs/results/endpoint-rotation-average/channel-exchange.png)

[Conditional name concentration](docs/results/conditional-noun-concentration/README.md) appears predictive when the photo is fixed. On [identical pairs of sources](docs/results/conditional-noun-concentration/reciprocal.md), its between-class win rate is 18.834 / 19.577 percentage points lower when the sketch is fixed. Subtracting photo concentration reduces that gap to 3.122 / 4.907 points while leaving all two-source assignments unchanged. Neither [retained probability](docs/results/conditional-noun-concentration/retained.md) nor the [signed shift](docs/results/conditional-noun-concentration/change.md) passed the pilot criteria. [An exact AP decomposition](docs/results/conditional-noun-concentration/prefix.md) locates the Ext-1 loss after rank 100 and isolates the offsetting AP@200 denominator change on Ext-2. No new TU run.

## Earlier experiments

The Baseline 1 study combines text queries with sketch–photo visual evidence on the original galleries. The report includes the full Sketchy ablations, the `k` and `β` sweep, and checks of duplicate photo counts. [Study report and evidence](docs/results/baseline1-image-image-75/README.md)

The follow-up measures how B1 and the visual score depend on the particular drawing. It includes single-sketch retrieval results and a controlled comparison across different human drawings of the same source photo. [Follow-up report, ablations and per-query results](docs/results/query-cue-dependence/README.md)

Two studies trace that dependence inside CLIP. The first estimates which word pairs will change when an object is redrawn. The second holds word confidence and retrieval geometry fixed while exchanging the last block's carrier, attention weights and patch values. Both reports include official full-gallery results and distinguish interventions requiring the source photo from deployable retrieval. [Redraw and covariance results](docs/results/depiction-uncertainty/README.md) · [Word order and last-block interventions](docs/results/lexical-rank-calibration/README.md)

Some earlier protocols below estimate gallery statistics. The current B1 study uses fixed reference photos and excludes gallery adaptation. The two Sketchy unseen splits are the defaults for the earlier scripts. TU-Berlin and QuickDraw can be selected explicitly.

## Setup

Install a matching PyTorch and torchvision build for your machine, then install the remaining dependencies.

```powershell
python -m pip install -r requirements.txt
```

Supply a dataset root with this layout.

```text
Sketchy/
  photo/<class>/<image>
  sketch/<class>/<image>
```

## Reproduce the experiments

```powershell
python -m tf_sbir.benchmark --root <Sketchy> --output runs/global
python -m tf_sbir.patch_benchmark --root <Sketchy> --output runs/patch-fixed
```

The default runs evaluate both complete Sketchy splits. Use `--splits sketchy_1`,
`--splits sketchy_2`, `--splits tuberlin`, or `--splits quickdraw` with the
matching dataset root to run one split. Options for batch sizes, workers, device, and
cache location are available through `--help`. For an explicit local OpenAI CLIP
checkpoint, pass `--clip-checkpoint <ViT-B-32.pt>`. Models otherwise resolve through
OpenCLIP. `--encode-only` in the patch runner prepares spatial CLIP patch
caches for subsequent scoring. Each method writes a standalone JSON result. All encoders run under
inference mode with frozen weights. Batched cosine scoring uses the same
operation as the reference, and the patch sweeps reuse cached cosine rows.

| Global method | Score |
| --- | --- |
| `rgb` | Frozen CLIP cosine on the original inputs |
| `contour` | Sketch to the mean of two Canny views of each photo |
| `rrf` | Reciprocal rank fusion of RGB and contour |
| `centered` | Subtract the contour mean from the sketch side and the RGB mean from the photo side |
| `query_expansion` | Expand the centered query with RGB features of its eight nearest contour anchors |
| `local_residual` | Shift the centered query by paired RGB-minus-contour offsets from the same anchors |
| `procrustes` | Align centered contour features to their corresponding RGB features with an orthogonal map |

The patch runner uses `centered` to create a common shortlist. It evaluates uniform
query patches, ink-supported patches against RGB or contour, independent averaging
of RGB and contour matches, agreement at the same gallery patch, and agreement
after changing sketch line thickness. A contrast-weighted variant downweights
sketch patches that match the candidate pool uniformly. The centered patch
variants estimate one feature mean per gallery view and test whether removing
those offsets improves RGB matching or cross-view agreement. All variants use spatial tokens from the same frozen CLIP
visual encoder and the same gallery support positions. The reranker permutes the existing
scores within the shortlist and evaluates the complete gallery.

The fixed patch comparison uses a shortlist of 200 and a local score weight of
0.5. The following sweeps are exploratory because the configurations are
compared and selected using the official unseen splits. Labels are only
used in evaluation, and model weights stay frozen.

```powershell
python -m tf_sbir.benchmark --root <Sketchy> --output runs/global-exploratory --methods query_expansion local_residual --weights 0.25 0.75 1 --exploratory-unseen
python -m tf_sbir.benchmark --root <Sketchy> --output runs/global-exploratory --methods procrustes --weights 0.25 0.5 --exploratory-unseen
python -m tf_sbir.patch_benchmark --root <Sketchy> --output runs/patch-exploratory --methods patch_centered_ink patch_independent --top-k 100 400 --weights 0.25 0.75 --exploratory-unseen
python -m tf_sbir.patch_benchmark --root <Sketchy> --output runs/combined-exploratory --methods patch_centered_ink --shortlist-method local_residual --top-k 200 400 --weights 0.25 0.5 --exploratory-unseen
```

CUDA uses FP16 model inference and batched float32 cosine operations. The
TorchMetrics calls run in CPU workers and preserve the original order of
aggregation. Large score matrices and patch features are cached locally. Use
a fresh output directory when changing experiment inputs, or pass
`--resume` to skip configurations already completed with the same inputs.

## Evaluation

The ordered class lists, RGB resize to 224 × 224, CLIP normalization, and metric
conventions come from the [KD-SBIR reference repository](https://github.com/HieuNM1804/KD-SBIR).
The evaluator uses its positive score transform and query-averaged TorchMetrics
retrieval functions. Gallery positives are photos of the query class.

| Split | Unseen classes | mAP | Precision |
| --- | ---: | --- | --- |
| Sketchy-Ext-1 | 25 | mAP@all | P@100 |
| Sketchy-Ext-2 | 21 | mAP@200 | P@200 |
| TU-Berlin | 30 | mAP@all | P@100 |
| QuickDraw | 30 | mAP@all | P@200 |

The loader walks class folders in protocol order and sorts files within each
folder. It skips non-file entries inside class folders.

Run the local checks with `python -m unittest discover -s tests`.

## Colab

The [Sketchy to TU-Berlin report](docs/SKETCHY_TUBERLIN_TRANSFER_VI.md) gives results for parameters selected on both Sketchy splits and frozen before inference on all 30 TU-Berlin classes. The [per-class table](docs/results/tuberlin-per-class.csv) covers 2,130 queries against the full 27,262-photo gallery.

Clone the repository into the GPU runtime and install `requirements.txt`.
Point `--root` to the directory containing the dataset's `photo` and `sketch`
folders. Keep datasets, cache and run output under the runtime's local disk.
Reuse the same `--cache` across benchmarks to avoid repeated CLIP inference.

Tune `--batch-size` and `--workers` together on the runtime. Each source
photo in the contour encoder produces two model inputs. The crop encoder
interprets the batch size as a limit on the number of views. Use
`--crop-batch-size` and `--crop-workers` to tune crop inference separately
from the contour loader. Crop images move to the device as bytes and use a
table with the reference normalization values. For semantic
transport, `--score-batch` limits the number of simultaneous queries and
`--transport-buffer-mib` caps their gathered photo-view tensor. The memory used
by scoring and CLIP is additional to this buffer. The reference precision and
mAP functions continue to run through `--metric-workers` CPU threads.

Run `tf_sbir.semantic_benchmark --study partial-transport` to compare the
STiTch conditional score with SuperGlue-style partial matching on the same
shortlist and crop descriptors.


## Training-free research experiments

The [literature review in Vietnamese](docs/TRAINING_FREE_LITERATURE_VI.md)
covers cross-domain retrieval, modality alignment, vocabulary inversion,
test-time adaptation, and downstream segmentation. These experiments build
the index from unlabeled gallery photos and process each sketch independently.
The public vocabulary is the complete Open Images V7 class-name list. The
benchmark class lists are used for loading and scoring.

```powershell
Invoke-WebRequest -Uri 'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv' -OutFile open-images-v7-classes.csv
python -m tf_sbir.manifold_benchmark --root <Sketchy> --output runs/paper-manifold-b32 --exploratory-unseen
python -m tf_sbir.manifold_benchmark --root <Sketchy> --output runs/paper-diffusion-b32 --study diffusion --exploratory-unseen
python -m tf_sbir.manifold_benchmark --root <Sketchy> --output runs/paper-gallery-scales-b32 --study scales --score-batch 384 --metric-workers 6 --exploratory-unseen
python -m tf_sbir.semantic_benchmark --root <Sketchy> --vocabulary open-images-v7-classes.csv --output runs/paper-semantic-b32 --exploratory-unseen
python -m tf_sbir.semantic_benchmark --root <Sketchy> --vocabulary open-images-v7-classes.csv --output runs/paper-semantic-walk-b32 --study manifold --exploratory-unseen
python -m tf_sbir.semantic_benchmark --root <Sketchy> --vocabulary open-images-v7-classes.csv --output runs/paper-agreement-b32 --study agreement --exploratory-unseen
python -m tf_sbir.semantic_benchmark --root <Sketchy> --vocabulary open-images-v7-classes.csv --output runs/paper-consensus-b32 --study consensus --exploratory-unseen
```

All research experiments use the same frozen OpenAI CLIP ViT-B/32 checkpoint. The core and semantic manifold
experiments use the original RGB gallery and sketches. The agreement experiment
adds a visual path initialized from paired contour calibration. All encoders
remain frozen, and all rows use the existing TorchMetrics evaluator.
Use a separate output directory for each study.

The fixed fusion rows `fuse-k160-rgb-w0.6` and `fuse-k320-rgb-w0.6` use the same
settings on both splits. Both scored above 70% on all four metrics in the
public-vocabulary study. These are exploratory results selected on the official
unseen splits.

## Conference-method transfers

The gallery-only benchmark includes shared-neighbor and spectral ranking (`context`),
intermediate visual blocks (`layers`), and paired contour–RGB anchors (`asif`). The
public-vocabulary benchmark includes gallery prototype voting (`paired-concepts` and
`cluster-mine`), score normalization (`hubness` and `querybank`), test-time view
aggregation (`mta`), and conditional transport (`transport` and `transport-views`).
The `dense-transport` study uses ClearCLIP's patch features on the same ViT-B/32 checkpoint.
The [literature review](docs/TRAINING_FREE_LITERATURE_VI.md#các-cơ-chế-từ-hội-nghị-được-kiểm-tra)
links the source papers and describes the adaptations.

```powershell
foreach ($study in @('context', 'layers', 'asif')) {
    python -m tf_sbir.manifold_benchmark --root <Sketchy> --output "runs/sota-$study-b32" --study $study --exploratory-unseen
}
foreach ($study in @('paired-concepts', 'hubness', 'querybank', 'cluster-mine', 'mta', 'transport', 'transport-views', 'dense-transport')) {
    python -m tf_sbir.semantic_benchmark --root <Sketchy> --vocabulary open-images-v7-classes.csv --output "runs/sota-$study-b32" --study $study --exploratory-unseen
}
```

Both augmentation studies cache the added views. On CUDA, use `--batch-size 224
--workers 8` for `mta` or `--batch-size 252 --workers 8` for `transport-views` if
memory permits. Batch size counts the added images sent to CLIP for these studies.
