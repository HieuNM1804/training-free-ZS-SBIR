# Before running all Sketchy queries

The pilot cleared the mean and source gates in the frozen [study](study.py). The small gains, intervals crossing zero and unchanged Ext-2 source count make replication important. No changes to settings or control arms. Candidate `outside` alone can advance. Evaluate all nine arms from commit `3115b0fc68a815ed242a7ed458c3cc1074878631` on both entire splits with `--phase full`.

A transfer test requires all of the following.

- Full category AP above 75 and at least five points above the strong locked B1 on each split. Equal-split mean AP above the original WG, the centered variant and the reassigned prompt-plane control.
- Full within-class source win rate above WG on both splits. Equal-split mean above both centered and reassigned planes. The same comparison with WG must hold for mean AP and mean source win rate when restricting the summaries to queries whose source IDs were absent from the pilot.
- No drop in global source top-ten counts on either split, no increase in summed zero-hit count relative to WG.

These are exploratory continuation rules. Inspect class bootstrap intervals and all ablations even if a rule fails. Report any conflict with geometry alone and unprojected conditional evidence. Use no runner-up as a substitute. Only after a pass, freeze one configuration and its inference code before transfer. TU cannot select an arm.
