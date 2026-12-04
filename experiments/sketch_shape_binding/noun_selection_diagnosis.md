# Diagnosing which noun could recover a missed RGB category

These are post-inference analyses of the frozen primary run. The search for a class's best noun uses test relevance labels. Its result is a diagnostic ceiling. Neither table lookups nor labels enter the retrieval algorithm.

## Capacity of the eight selected nouns

For each sketch, let B be its measured baseline AP. For every one of the 601 nouns, its unit output embedding and original RGB gallery determine a fixed ranking. The archived lexical-utility run scored the singleton ranking against each class. Validate those mappings against this run's class order, dictionary, gallery digest, constants, evaluator and direct metric replay. Let I be the largest singleton AP among the sketch's eight nouns and A the largest across all 601. The gain from an oracle choosing the original ranking or one of its eight singletons is max(B,I) − B. Allowing it to choose any public singleton adds max(B,A) − max(B,I). Either gain would require a way to identify a useful noun from the sketch. Mixtures of multiple words can realize additional rankings.

## Does a known geometric fact help select that noun?

For each public noun calculate the frozen sketch encoder's cosine preference between wide and tall text descriptions of that noun. Convert the preference to binary log odds z with the checkpoint's own contrastive temperature. The same ink variances that define a give a distribution over axes with horizontal mass (1+a)/2. Under this distribution the mean log probability of the measured axis is a z/2 − log(2 cosh(z/2)). Add this single evidence term to the original β = 30 noun scores. Full-sign, opposite-sign and zero-sign conditions share the same entropy term. The candidate list and the words read by each condition are fixed before opening the class-specific retrieval utilities.

Test whether the physical sign identifies nouns with higher singleton RGB AP within the original eight. Weight each of the 28 pairwise comparisons by the absolute difference in singleton AP. Pairs with identical utility contribute zero and a tie in predicted evidence receives half credit. Report means across queries and categories, actual selected-singleton AP and the best available utility in the updated top eight. These measurements apply to the noun-selection step. The mAP of a new top-eight mixture would require a separate retrieval evaluation.

The class-name-free ablation in distribution-conditioned attribute selection found that attribute-only classification and classification with a supplied class name can give different conclusions. Its model selects attributes using training images of each class. Our test measures one attribute on the input sketch and inspects the relative utility of alternative public nouns without using class exemplars for inference. [Distribution-Conditioned Attribute Selection, §4 and Table 1](https://arxiv.org/html/2607.18695v1)
