# Exact numerator and normalizer intervention

Diagnostic only; no proposed method. Public dictionary expansion alters both the numerator of posterior agreement and the two softmax partition functions. This experiment separates those changes algebraically without fitted parameters or target category names in inference.

Let A be the original 601 words, B the public-only additions, E_d(w)=exp(100*x_d dot t_d(w)), and Z_d(S)=sum over S of E_d(w). Native agreement uses N_A/(Z_q(A) Z_g(A)). Expanded agreement uses (N_A+N_B)/(Z_q(A+B) Z_g(A+B)). Evaluate all four combinations of numerator A versus A+B and normalizer A versus A+B. For sketches, apply the formula per original/flip view and then average, as in the baseline.

The numerator-only arm can exceed one; it is an unnormalized diagnostic. Assert finite coefficients and scores. It is not a probability model or recommended retrieval method. No calibration or hyperparameter selection is performed. Numerator and denominator interventions are not combined with donor64. Measure paired query effects and the factorial interaction; compute class summaries only after rankings.

Use the same pilot paths and full galleries as public-vocabulary-control, all three benchmarks. All computation runs on offline Kaggle with gradients disabled. Reuse exact public banks, original601 columns, and restored frozen image features. Verify native and expanded endpoints against archived AP, and verify every metric with an independent rank formula. A successful calibration control would explain a failure mode but would not meet the user's methodological novelty requirement.
