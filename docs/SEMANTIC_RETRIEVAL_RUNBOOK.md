# Kaggle runbook: two text-only retrieval baselines

Branch: research/semantic-retrieval-baselines. All numerical work runs in offline Kaggle; local operations only edit source and transfer/hash artifacts. The release folders are research/text_context_consensus and research/text_concept_map. Each contains encode.py,retrieval.py,evaluation.py,run.py,launch.py and verification code. The original baseline branch is preserved.

Prerequisites are the project's restored /kaggle/working/clip-rank runtime: words.json,vocab.json,merges.txt,sketchy/classes.json,original image feature shards,contour-occupancy/data.py,runtime-recovery/prompts.py,and residual-evidence-audit/native_clip.py. The original OpenAI checkpoint is /kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt. Do not substitute another checkpoint. The current original-only cache's legacy flip slot duplicates the original; both releases explicitly use q[:,0].

Copy each complete release folder into /kaggle/working/clip-rank/text-context-consensus or text-concept-map respectively. launch.py constructs frozen text banks and runs all three full benchmarks on two GPUs. Existing transfer helpers .review/text_consensus_upload.py and .review/text_concept_map_upload.py perform this copy and launch through the notebook bridge; they are local orchestration, not numerical execution.

```bash
python /kaggle/working/clip-rank/text-context-consensus/launch.py
python /kaggle/working/clip-rank/text-concept-map/launch.py
```

Run these sequentially when sharing two T4 GPUs. For a single benchmark after encode.py has produced banks.pt:

```bash
python /kaggle/working/clip-rank/text-context-consensus/run.py --split sketchy_1
python /kaggle/working/clip-rank/text-concept-map/run.py --split sketchy_1 --vocabulary closed --rule map
```

Consensus uses six sketch prompts: a sketch of a {};a black and white sketch of a {};a simple drawing of a {};a line drawing of a {};a doodle of a {};a hand drawn sketch of a {}. Photo prompts: a photo of a {};a photograph of a {};a photo of the {}. Each template ends with a period. Text vectors are normalized individually. Mean logits at scale80/100 yield geometric posterior consensus. Do not normalize the averaged text vector, which changes the tested method. The final score remains posterior dot.

MAP uses a drawing of a {}. and a photo of the {}. at scale100,with normalized target names(lowercase;underscores/hyphens to spaces). The score is max over concepts of query_probability times photo_probability. MAP here names that deterministic maximum-product rule; no calibration or independence theorem is claimed. Use --vocabulary original/augmented/closed and --rule map/marginal for controls. Closed consumes known target class names.

Outputs include full per-query AP/precision,query/gallery labels used only for evaluation,path hashes,canonical checks and JSON reports. Release verification compares AP to the survey and NumPy formulas. It needs the corresponding survey output folders,so it is a replay audit rather than a generic unit-test command. Archive SHA-256 and verification.json are retained under docs/results/text-context-consensus and docs/results/text-concept-map.
