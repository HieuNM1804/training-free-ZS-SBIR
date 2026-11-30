# Trạng thái nghiên cứu sau đối chứng context và inference chung

Goal vẫn active: một method training-free, tuyệt đối không gradient/training, nguyên lý độc lập và novelty đủ mạnh, mục tiêu +4–5 mAP. Chưa đạt; không có publication candidate được giữ lại trong lượt này. User đã rút các AGENTS cũ; không lấy các ràng buộc chỉ xuất phát từ đó làm lý do tự động loại prior art. Giữ rõ các protocol khác nhau và không lách yêu cầu không training bằng cách chỉ đóng băng encoder.

## Bằng chứng mới

- `semantic-moment-feasibility`, commit `8cc65a2`: covariance từ unit text directions làm component means không PSD. Chẩn đoán hẹp, không tái lập/bác bỏ toàn Frolic. Thư mục working của phiên cũ đã mất; toàn audit đã tính lại và kiểm chứng trên cache mới.
- `dualprompt-sbir-control`, commit `6886c2c`: full Sketchy baseline 75,341994/72,686762; adaptation DualPrompt 76,692009/74,554569 (+1,350014/+1,867815). Additive-context 76,471311/73,799521. Giữ prior-art control novelty thấp, không là contribution.
- `target-mediated-context`, commit `020e8c1`: cùng 768 query của pilot mới, matched-position noun-trajectory intervention +0,228721/−1,116240; kém additive +1,135961/+2,069477. Same-prompt replay 0, batch/singleton <4,77e-7; reject fixed candidate.
- `lame-cross-domain-control`, commit `eee9490`: output-only inference, all unlabeled query cohorts, pilot evaluation768. Joint cross-domain −0,193525/−3,944813, không vượt degree-preserving randomized-cross null −0,047714/−3,165452. Đây là transductive prior-art control novelty thấp, không bằng chứng novelty hoặc lợi ích cross-domain.

Replay AP theo công thức rank độc lập sai số tối đa 2,384e-7. Mỗi nhánh có source và artifact tại `docs/results/`. Không chấm TU cho các hướng mới chưa vượt điều kiện phát triển. Không push.

## Runtime đã khôi phục

Kaggle offline hai Tesla T4, Python3.13.16, torch2.11.0+cu130. Checkpoint chỉ có B/32 tại `/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt`. Dữ liệu Sketchy và TU vẫn gắn vào notebook. Root `/kaggle/working/clip-rank` được khôi phục từ dependency archive của repo. Source loader/evaluator, BPE, public vocabulary601, native encoder được checksum trước khi chạy. Hai worker rebuild hết gallery và query của hợp hai split Sketchy; không tái tạo mọi feature của lịch sử.

Input đã stage từ mounted data sang `sketchy/staged-input` (~837 MB) để tránh I/O làm GPU chờ; `sketchy/input` là symlink. Cache `tu-photo-{0..3}.pt` và `tu-sketch-{0..3}.pt` nằm ở `sketchy`, tuple(names,original,flipped_or_None). Caches mới theo thứ tự tên alphabet; pilot seed42 không trùng pilot cũ về path, nên chỉ so các điều kiện cùng cache hiện tại. Full baseline xác nhận gần mốc lịch sử. Nguồn khôi phục nằm trong `semantic-moment-feasibility/research/runtime_recovery` và evidence DualPrompt.

Mọi numerical computation/inference/evaluation ở Kaggle. Local chỉ đọc/sửa source, Git và truyền/kiểm tra hash artifact. Bridge `.review/Submit-KaggleJob.ps1` vẫn dùng được. Lần tiếp tục cần đọc trạng thái/process thực trước khi launch; không suy từ notebook state file rằng process còn chạy. Các process của lượt trên đã hoàn tất.

## Điều cần giữ cho bước tiếp theo

Không tiếp tục dò layer/padding/strength của noun mediation đã loại. Không gọi graph smoothing, activation patching hoặc correlation prompts thành novelty mới. Các nhánh lâu đời như `depiction-token-paths`, `gallery-conditioned-word-senses`, `paired-patch-interaction-diagnosis`, `forced-pair-alignment`, `natural-depiction-donors` đã có kết quả âm sâu; phải đọc phạm vi thí nghiệm trước khi đề xuất lại.

Một câu hỏi khoa học còn chưa được kiểm chứng ở lượt này: cạnh đúng cùng lớp có thể nối hai posterior **tên từ** khác nhau; ép chúng đồng thuận như cùng nhãn có thể sai với categorical SBIR. Edge purity của LAME không tự chứng minh lời giải thích này. Cần đo riêng sự bất nhất tên từ trên quan hệ cùng nội dung trước khi phát triển một cơ chế suy luận quan hệ tương đương. Clustering/OT/label propagation đã có prior art; đây chưa phải một method được khóa và chưa có căn cứ dự đoán +4–5.
