# Frozen-state recurrence pilot

The hypothesis is that repeated use of the frozen final CLIP block can settle on a more useful semantic state with fixed image evidence.

Let c and P denote the CLS and patch states entering block 12. Fix keys and values from LN1([c,P]). Start z0=c. Use LN1(zt) as the query of the original attention operation, add its output to c, and apply the original residual MLP. This defines z(t+1)=F(zt;c,P). Read z1, z2, z4 and z8 through the frozen final LayerNorm and projection.

Deep Equilibrium Models motivates testing a fixed-point formulation. That paper trains an implicit model. It supplies no guarantee that repeating a frozen CLIP block will converge or improve recognition. Both properties need evidence here. [NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

Use both complete unseen Sketchy splits, seed 42, 601 approved Open Images nouns, and the locked drawing/photo templates. Every image is processed independently. Compare all iterations through semantic dot product and the original KD-SBIR evaluator. All pilot variants use the original image orientation. The established Semantic baseline also averages reflected sketch evidence. The one-step result supplies the controlled comparison, while the established baseline remains the performance target.

Report relative CLS changes, the fraction below one percent at iteration eight, full retrieval mAP and precision, and every tested iteration count. Convergence alone is insufficient evidence of improved retrieval or methodological novelty.
