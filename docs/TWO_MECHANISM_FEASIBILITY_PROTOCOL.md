# Two-mechanism performance feasibility, not a contribution

The updated objective permits two independently justified methods with convincing ablations and approximately 80/77/80 mAP on Sketchy Ext-1/Ext-2/TU-Berlin. This experiment measures whether existing gains are complementary before proposing a new mechanism. It does not declare the combination novel.

Freeze two existing low-novelty semantic controls: WaffleCLIP's 15 random-word descriptors with seed42, and the gallery-co-report DualPrompt adaptation already evaluated in this project. Use each separately with and without the existing 64-neighbor mean gallery posterior. The graph uses native normalized photo features, excludes self, and is identical across all arms. No combination of WaffleCLIP and DualPrompt is tested. There is no parameter search or label-dependent inference.

Six conditions: semantic; semantic+donor64; Waffle; Waffle+donor64; DualPrompt; DualPrompt+donor64. For each prior-art pair, report the paired interaction AP(combined)-AP(text)-AP(donor64)+AP(semantic), class-macro summaries and improvement overlap. Positive interaction is complementarity evidence, not methodological novelty or proof of cross-domain alignment.

First use exactly the 768 saved query paths per Sketchy split and the full galleries. The two T4s process one split each. A promising paired result advances to full Sketchy and then TU-Berlin, using unchanged settings. All numerical work, model execution and evaluation run on offline Kaggle. Model parameters remain frozen and gradients disabled. Local operations only prepare source, transfer files, inspect reports and preserve artifacts.

The semantic controls have published precedents: [WaffleCLIP, ICCV 2023](https://github.com/ExplainableML/WaffleCLIP) and [DualPrompt, ICLR 2026](https://github.com/xiemk/DualPrompt). The 64-neighbor update is explicitly a project control already judged insufficient as a contribution. A successful score alone cannot satisfy the updated objective; a subsequent method must have its own scientific hypothesis and falsifying ablations.
