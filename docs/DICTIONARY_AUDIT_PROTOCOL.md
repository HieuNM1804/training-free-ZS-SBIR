# Dictionary coverage audit after the failed SITH adaptation

This is a mechanism diagnostic, not a retrieval method. The previous SITH pilot left a sparse reconstruction residual near 0.97 and most gains at the floor. Distinguish a defective solver from insufficient semantic coverage of the decoded directions.

For each full Sketchy gallery, retain the same frozen model, public photo dictionary, mean reference and five-atom coherent pursuit. Compare 256 dictionary atoms (positive control), 256 gallery embeddings, 256 decoded output singular directions sampled from blocks 8–11, the negatives of those directions, and 256 random residual directions passed through exactly the same decoder. Seed 42 fixes all samples. No benchmark class names enter the dictionary or circuit assignments.

Report residual norm, explained target energy and cosine with reconstruction. KKT checks refer to the chosen support, not global sparse optimality. Positive dictionary atoms must reconstruct within 1e-5. Random residual directions are decoded through the same final LayerNorm and projector, so the comparison does not mix two projection procedures. Sign controls expose sensitivity of the interpretation to orientation; they do not by themselves prove the entire method invalid.

Every numerical calculation runs in Kaggle offline, one split per T4, inference_mode and frozen weights. No gradients, training, new checkpoint or extra data. The two galleries overlap and the model is shared, so they are not independent confirmations. No mAP improvement is claimed by this audit. If singular directions are no more reconstructable than matched random directions, do not interpret their sparse noun coefficients as identified semantic circuits or continue tuning this SITH adaptation.
