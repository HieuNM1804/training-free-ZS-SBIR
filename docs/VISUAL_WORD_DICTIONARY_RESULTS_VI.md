# Từ vựng được render thành ảnh: có OCR, không đủ cho SBIR

**Kết luận:** dừng hướng này. Việc CLIP nhận ra chữ không bảo đảm biểu diễn chữ qua visual tower có thể thay text bank trong retrieval. Đây là diagnostic có novelty thấp, chưa phải contribution.

Pilot 768 query seed 42 mỗi split, toàn bộ gallery 17.100/12.552 ảnh. Chỉ dùng 601 từ hiện có, font DejaVu Sans đã có trong Kaggle; chữ đen nền trắng 224x224. Cùng CLIP ViT-B/32 đóng băng, scale 100, semantic dot, query hai view và gallery một view. Toàn bộ inference/evaluation trên hai GPU T4 Kaggle offline, không gradient/training.

| Dictionary | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Text bank baseline | 76,4591 | — | 71,6336 | — |
| **Chữ qua visual encoder** | **41,6561** | **-34,8030** | **40,4536** | **-31,1800** |
| Đảo chữ cái trong mỗi từ | 12,2784 | -64,1807 | 10,2286 | -61,4050 |

Kiểm tra nhận dạng 601 từ: vector chữ ảnh truy hồi đúng text vector top-1 **97,005%** qua drawing bank và **94,676%** qua photo bank. Sau đảo chữ cái, còn 12,313% và 13,478%; median rank tăng từ 1 lên 20/25. Có 5/601 chuỗi không đổi sau permutation; đối chứng không hủy hoàn toàn khả năng đọc. Đây là kiểm tra identity của từ công khai, không dùng category label benchmark trong thuật toán.

Kết quả cho thấy dictionary chứa thông tin từ vựng nhưng không cho geometry retrieval đủ tốt khi áp trực tiếp cho ảnh/sketch. Không được suy ra modality gap là nguyên nhân duy nhất; cũng không chứng minh mọi rendered prompt sẽ thất bại. Không mở font search, temperature tuning hoặc fusion để cứu một đối chứng đã không đạt gate.

Hash tham số trước/sau không đổi. Tất cả module eval, requires_grad false và inference_mode. Batch replay error 5,89e-7; hai GPU sinh dictionary khớp bit và image hashes giống nhau. Replay AP/P của cả hai cấu hình ở cả hai split có sai số 0. Encoding gồm loading/checks mất 14,33/14,21 giây; evaluation 6,55/2,57 giây.

Font nằm trong matplotlib offline, SHA-256 `3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22`. Archive nhỏ đã xác minh SHA-256 `07e5da06e4c603d13cee007a2459cd79d8594ddddedf89a61f384e065e975917`. Lần xuất kèm bank vượt giới hạn bridge, bị phát hiện truncated và không được chấp nhận; bank vẫn ở Kaggle. Không chạy numerical work local.

[Verification](results/visual-word-dictionary/verification.json), [Ext-1](results/visual-word-dictionary/sketchy_1.json), [Ext-2](results/visual-word-dictionary/sketchy_2.json). Nguồn động lực: [Multimodal neurons, OpenAI](https://openai.com/index/multimodal-neurons/); không tuyên bố việc dùng chữ qua CLIP là mới. Mục tiêu +4–5 điểm mAP và contribution độc lập vẫn chưa đạt.
