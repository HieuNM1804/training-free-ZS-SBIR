# Gallery concept coverage

The experiment tests whether a task-level inventory inferred from unlabeled gallery images improves the existing semantic channel. This is a diagnostic of the vocabulary hypothesis. Facility-location selection has prior art and its application alone is insufficient methodological novelty.

For photo i and public noun w, compute the frozen CLIP score L(i,w). Subtract the smallest score in each row to obtain nonnegative utilities. Select a set S to maximize the sum over gallery photos of the maximum utility among words in S. Greedy addition chooses the word with the largest remaining gain. The objective is monotone submodular. Record all gains and check that they decrease along the greedy path. [Submodularity in Data Subset Selection and Active Learning, ICML 2015](https://proceedings.mlr.press/v37/wei15.html)

Evaluate prefixes of size 32, 64 and 128. Controls use the same sizes but select words by total photo posterior mass. A seed-42 random subset of size 64 checks whether reducing the dictionary arbitrarily suffices. The baseline retains all 601 words. These cardinalities are exploratory choices, not estimates from class labels.

Use the same frozen CLIP ViT-B/32, drawing and photo templates, sketch reflection averaging and semantic dot product in every condition. Apply softmax within the chosen vocabulary. No sketch contributes to vocabulary selection. Gallery labels are only used to establish the existing benchmark split and score retrieval. The gallery itself is available at inference, as in previously authorized indexing methods.

Run both complete unseen Sketchy splits on the two Kaggle T4 devices with seed 42. Score every condition using the original KD-SBIR metric function. Ext-1 uses full-gallery mAP and P@100. Ext-2 uses mAP@200 and P@200. Save selected word IDs and names, source code, per-query metrics, elapsed times and completed-condition counts.

A positive result would establish that dictionary support matters in this configuration. It would still require a new mechanism and independent transfer evidence to meet the research goal. A negative result would concern the tested coverage objective and controls, not every possible task-vocabulary discovery method.

The follow-up cutoff diagnostic evaluates the same rankings using both existing KD-SBIR cutoff definitions. Its columns are AP over the full gallery, precision at 100, AP at 200, and precision at 200. The headline benchmark definitions stay Ext-1 full-gallery AP and Ext-2 AP at 200. The alternate cutoff columns are retrospective diagnostics. They test whether a difference between split outcomes could be explained by using different retrieval depths.

The diagnostic includes Semantic, coordinate masking, gallery-only conditioning and conditioning both sides. The vocabulary and input images stay fixed. Each metric is computed by the original evaluator with the corresponding dataset cutoff flag. No alternate metric is used to select a new TU configuration. Comparing those columns cannot by itself establish cross-domain generalization, because both benchmarks use the same sketch-to-photo direction.
