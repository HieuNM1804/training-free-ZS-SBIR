# P1065 | Pairwise word contrasts invariant to two prompt changes

P959 attributes most lost AP to pairs with different winning words. P630 limits fixed opposite shifts. P1007 motivates order versus concentration. Use one 32875-token vocabulary. For each RGB image x, j maximizes x dot drawing(j). For each i, project the text contrast T_i-T_j off the span of D_i and D_j, where D is the photo minus drawing embedding for that word. Softmax of the resulting margins times 90. One dot, N49 sketch and F49 photo, frozen B32. No partner images used in encoding. Only the neutral prompt chord control uses CPU GEMV in Kaggle.

Same pilots as P1064, all photos. Reject unless +4 over Z, positive paired class bootstrap CI95 versus P376, and at least 80 on both. Require benefit over midpoint and permutation and higher gain for the order than mass swap. Test exact matched P376 and all 25 visual control outputs. Guard uses 1e-6. No test TU.
