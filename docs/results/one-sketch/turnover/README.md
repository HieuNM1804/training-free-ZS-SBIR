# P04 · Sketchy Ext‑1 pilot · 500 paired evaluator outputs

The stored ID lists uniquely match **query versus Z** on all 500 ordered pairs of counts. The mode named **same** has no identifiable lists here. Its mean AP@all difference versus Z is 1.045 points. This is a retrospective description of query versus Z, with no new rankings, model inference or method selection.

The 85 net losses account for 79.484% of gross AP loss. Exchanges with equal counts account for 43.178% of exits but only 12.459% of gross loss. Even without a changed relevant set, 49 queries lose AP. The 50 largest exit lists contain 47.490% of exits. The 50 largest AP drops contain 80.821% of loss. Ties follow archive order.

AP is AP@all on 0–100. Z AP, Z hits@200 and ΔAP are means. Gross loss sums negative AP changes in absolute points. In and Out count relevant photo events across rows. Repeat out is the fraction of exits also seen exiting on another query anywhere here. Net is In minus Out. Groups across different partitions overlap.

| Group | n | Z AP | Z hits | ΔAP | AP− | AP+ | Gross AP loss | In | Out | Repeat out % | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 500 | 76.489 | 164.488 | 0.827 | 233 | 267 | 596.391 | 4074 | 3247 | 33.569 | 827 |
| AP− | 233 | 76.803 | 164.494 | -2.560 | 233 | 0 | 596.391 | 789 | 1921 | 31.910 | -1132 |
| AP+ | 267 | 76.215 | 164.483 | 3.783 | 0 | 267 | 0.000 | 3285 | 1326 | 35.973 | 1959 |
| AP tie | 0 | NA | NA | NA | 0 | 0 | 0.000 | 0 | 0 | NA | 0 |
| Net− | 85 | 57.546 | 131.835 | -5.481 | 73 | 12 | 474.034 | 222 | 1401 | 31.192 | -1179 |
| Net+ | 100 | 57.517 | 131.620 | 8.559 | 6 | 94 | 17.241 | 2450 | 444 | 24.775 | 2006 |
| Equal, exchanged | 233 | 95.577 | 199.549 | 0.100 | 105 | 128 | 74.305 | 1402 | 1402 | 38.730 | 0 |
| No exchange | 82 | 65.020 | 138.793 | 0.002 | 49 | 33 | 30.811 | 0 | 0 | NA | 0 |
| Z hits = 200 | 255 | 94.815 | 200.000 | -0.009 | 118 | 137 | 107.127 | 1277 | 1296 | 38.735 | -19 |
| Z hits < 200 | 245 | 57.414 | 127.527 | 1.697 | 115 | 130 | 489.264 | 2797 | 1951 | 30.138 | 846 |

## Initial AP and saturation

| Group | n | Z AP | Z hits | ΔAP | AP− | AP+ | Gross AP loss | In | Out | Repeat out % | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–25 | 57 | 11.592 | 14.333 | 3.218 | 28 | 29 | 43.478 | 748 | 136 | 28.676 | 612 |
| 25–50 | 49 | 37.308 | 85.980 | 3.152 | 22 | 27 | 95.254 | 767 | 397 | 29.219 | 370 |
| 50–75 | 47 | 64.602 | 177.277 | 3.567 | 20 | 27 | 123.116 | 551 | 369 | 34.959 | 182 |
| 75–90 | 61 | 84.326 | 194.672 | -0.425 | 23 | 38 | 187.355 | 380 | 636 | 26.415 | -256 |
| 90–95 | 80 | 92.816 | 198.488 | -0.732 | 33 | 47 | 112.979 | 492 | 568 | 32.746 | -76 |
| 95–100 | 206 | 97.816 | 199.650 | -0.036 | 107 | 99 | 34.210 | 1136 | 1141 | 39.614 | -5 |

Bands include their lower endpoint and only the last includes its upper endpoint. Z already has 200 hits for 255 queries, limiting further hit gains, while AP@all can still rise. Below that ceiling the mean gain is 1.697 points. Z AP of 75–95 shows positive changes more often than negative ones yet a negative mean. Conditioning on baseline and reusing it in the difference can induce dependence. The ceiling is a plausible constraint, with no causal attribution.

## Concentration of photo IDs

| Event | Events | IDs | Once | Repeated IDs | Max frequency | Top 10 IDs % | Top 10% IDs % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Entered | 4074 | 3217 | 2517 | 700 | 5 | 1.031 | 19.661 |
| Left | 3247 | 2662 | 2157 | 505 | 5 | 1.232 | 18.910 |

Top decile size rounds up. 1009 IDs move both ways on different queries. Repeated exits make up 31.910% of exits on AP decreases and 35.973% on gains. These event fractions weight large lists heavily.

## Do two harmed queries lose the same photos?

| Cumulative strata | Rows | Pairs sharing exits | Both harmed pairs | Shared exits | Both harmed exits | Expected | Ratio | Excess omitting one class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Class | 500 | 354 | 96 | 676 | 243 | 149.521 | 1.625 | 55.532 to 105.479 |
| + hit ceiling | 481 | 251 | 70 | 488 | 196 | 112.559 | 1.741 | 55.980 to 88.299 |
| + net sign | 327 | 161 | 35 | 321 | 111 | 96.963 | 1.145 | 4.219 to 18.432 |
| + Z AP bands of 25 points | 285 | 144 | 23 | 224 | 35 | 38.915 | 0.899 | -9.856 to 0.481 |

For every unordered within-stratum pair, count the intersection of the exit lists. An ID leaving on k queries contributes k(k−1)/2 pair events in a stratum. Under random reassignment of the h negative signs among n queries holding intersections fixed, the expectation for both harmed is the shared count times h(h−1)/[n(n−1)]. Sum over strata with 2 ≤ h < n, excluding deterministic comparisons. The last column shows the range of observed minus expected when dropping one class at a time. AP bands here have fixed width 25 points. Net sign is a post-change descriptor. The apparent excess changes substantially with stratification and coverage. The last row has only 23 harmed pairs sharing exits. It cannot establish a recurring harmful subset or rule one out. Pair counts are dependent, and these are descriptive expectations only.

## Class totals by gross loss

The first three classes account for 30.895% of gross loss. 6 classes decline in mean AP. Parrot has net hit gains despite losing mean AP.

| Group | n | Z AP | Z hits | ΔAP | AP− | AP+ | Gross AP loss | In | Out | Repeat out % | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| parrot | 20 | 74.153 | 151.250 | -0.291 | 11 | 9 | 70.701 | 265 | 223 | 27.803 | 42 |
| camel | 20 | 77.843 | 172.350 | -1.211 | 8 | 12 | 62.877 | 186 | 257 | 52.529 | -71 |
| ray | 20 | 51.721 | 117.350 | -1.886 | 15 | 5 | 50.677 | 34 | 135 | 42.963 | -101 |
| snail | 20 | 81.197 | 176.200 | 0.224 | 11 | 9 | 43.307 | 108 | 91 | 37.363 | 17 |
| deer | 20 | 88.518 | 175.950 | -0.872 | 10 | 10 | 42.643 | 191 | 265 | 42.642 | -74 |
| tank | 20 | 80.046 | 160.100 | -1.933 | 10 | 10 | 41.172 | 135 | 223 | 43.498 | -88 |
| pineapple | 20 | 88.779 | 187.800 | -1.262 | 9 | 11 | 35.738 | 56 | 150 | 30.667 | -94 |
| butterfly | 20 | 63.617 | 125.650 | 1.836 | 12 | 8 | 29.712 | 166 | 91 | 17.582 | 75 |
| windmill | 20 | 54.458 | 124.200 | 1.914 | 11 | 9 | 24.617 | 234 | 120 | 20.000 | 114 |
| teddy_bear | 20 | 87.736 | 180.850 | 0.971 | 10 | 10 | 23.289 | 237 | 98 | 36.735 | 139 |
| squirrel | 20 | 67.462 | 135.650 | 4.904 | 9 | 11 | 20.561 | 317 | 106 | 27.358 | 211 |
| bell | 20 | 55.919 | 166.800 | 0.429 | 8 | 12 | 20.292 | 107 | 49 | 8.163 | 58 |
| tree | 20 | 54.836 | 136.100 | 0.163 | 11 | 9 | 18.663 | 124 | 99 | 12.121 | 25 |
| umbrella | 20 | 60.037 | 145.200 | 2.060 | 10 | 10 | 18.352 | 28 | 70 | 25.714 | -42 |
| harp | 20 | 69.961 | 178.850 | 2.655 | 7 | 13 | 16.108 | 81 | 17 | 11.765 | 64 |
| rifle | 20 | 84.733 | 180.450 | 0.109 | 7 | 13 | 13.169 | 192 | 189 | 35.979 | 3 |
| swan | 20 | 81.867 | 174.650 | 1.551 | 6 | 14 | 12.039 | 106 | 74 | 32.432 | 32 |
| cup | 20 | 81.340 | 164.000 | 0.740 | 11 | 9 | 11.269 | 181 | 139 | 27.338 | 42 |
| wheelchair | 20 | 92.504 | 190.000 | 1.079 | 11 | 9 | 10.642 | 101 | 35 | 51.429 | 66 |
| scissors | 20 | 85.803 | 187.300 | 1.153 | 6 | 14 | 8.644 | 138 | 90 | 25.556 | 48 |
| volcano | 20 | 90.378 | 189.300 | 0.724 | 9 | 11 | 6.401 | 178 | 150 | 30.000 | 28 |
| wine_bottle | 20 | 91.597 | 190.350 | 0.736 | 11 | 9 | 6.111 | 167 | 143 | 40.559 | 24 |
| chicken | 20 | 81.998 | 167.600 | 2.502 | 7 | 13 | 4.308 | 272 | 109 | 22.936 | 163 |
| horse | 20 | 88.237 | 179.950 | 1.550 | 8 | 12 | 3.771 | 235 | 166 | 38.554 | 69 |
| airplane | 20 | 77.477 | 154.300 | 2.836 | 5 | 15 | 1.329 | 235 | 158 | 25.949 | 77 |

## Verification and limits

Run `node analyze.mjs` here with Node 24 and Python with NumPy on PATH. No random draws. The script checks input SHA-256, run metadata, all 12 modes × 6 global and class means within 1e-10, unique ordered sketch IDs and class paths, 20 per class, and row counts against query. It checks distinct disjoint integer photo IDs within gallery bounds per row, consistent classes across occurrences and net hit arithmetic. The ID lists have no embedded query keys. Matching is positional and cannot exclude equal-length swaps. Only relevant membership changes are available. Retained rank movement, wrong-photo substitutions, ID exposure rates and individual AP contributions cannot be recovered from these files. Use only after evaluation.

```
90d571c397b7c885554ab152ebd0dd1db3d79001217622e6640c72e8e51c283e  paired.npz
012908f7876fa6c44beaa00581e4f1f91d8107d6d3c2ef8142785deccf4e7473  run.json
82de8370c0007906dff4fc08117d90e5d2f3baf35392894a125da3d74490df73  summary.json
e552a5ec00d43e161b5027224e2cda995744d2931f37fefd72402ff4d4ffd2cb  entered_left.json
b0041b24247e796ab868e178dcf8952bd8691b16d31957979818c841b0491557  ordered sketches joined by LF
b051a3996dda5f8347495900e970f13f4dc62e0e1abd6fc92c4a90947a451056  analyze.mjs
```
