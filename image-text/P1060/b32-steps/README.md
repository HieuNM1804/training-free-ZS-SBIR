# ViT-B/32 step diagnostics

[Paired AP per sketch](paired-ap.png) and [order changes and readout interaction](order-changes.png). Run `python plot.py` and `python plot_errors.py` here with NumPy and matplotlib. Each figure also has a PDF version.

The first figure uses full P1060 galleries. The second uses [V067](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/main/ket-qua/visual-2/V067) for the left panel. Pass the path to V067/full2/split1/14179.npz as an argument to plot_errors.py to verify the paired AP and refresh flips.csv. The 16 fixed comparisons per sketch each pit a same-class non-source photo against a different-class photo. Counts refer to sampled comparisons, not unique photos or independent trials. All gallery entries remain in the AP evaluation. The right panel reports class bootstrap intervals for each mean. The plots describe changes in ordering. They cannot identify which image regions or internal terms caused them.
