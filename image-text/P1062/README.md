# P1062 | Where does frozen B/32 FP lose AP?

Post-hoc only. No new model, tuning or reranking. Use `python audit.py PATH_TO_VISUAL_2` with V067/full2, V124/pilot1 and V125/pilot1 from [visual-2](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/main/ket-qua/visual-2) and [P1060](../P1060) alongside P1062. Original AP and query identities checked against P1060. TU excluded.

Full data in depth.csv use APall for both splits. The share of total missing AP attributable to a group is n_group times (100 minus group AP) divided by n times (100 minus overall AP). The last column restricts that numerator to the AP cost of positives ranked after 1000. The P100=100 subset overlaps the P100>=90 subset.

Rival.csv uses two source-disjoint pilots per split with 12 sketches per class per pilot. For each sketch, pick the most frequent wrong category in ranks 1-100. Compare with the most frequent wrong category pooled over the other 11 sketches of its true category. Equal maxima split credit. Each percentage is over wrong photo occurrences in ranks 101-200, including duplicates. Paired intervals resample classes 10000 times with seed 42. These rank windows are dependent. The analysis uses labels after scoring only and cannot identify an encoder cause. A majority of wrong photos in the first 100 need not belong to a single class.
