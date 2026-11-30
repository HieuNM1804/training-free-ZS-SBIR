# Checkpoint nghiên cứu tương tác chữ–hình

Lượt này tạo bằng chứng mới: triển khai một phép đo interaction với năm điều kiện, chạy trên hai T4 Kaggle offline, phát lại kết quả và lưu nguồn/artifacts. Đây là tiến triển kiểm chứng, chưa phải đạt mục tiêu method mới +4–5 mAP.

Primary dùng dấu interaction đã định trước giảm **8,0233 / 13,2846 điểm mAP** ở Ext-1/Ext-2, trên 256 query seed 42 và full gallery. CLIP nhận đúng chữ riêng 97,0050%, nên không thể giải thích đơn giản bằng việc word strip không đọc được. Primary vẫn kém baseline cùng 16 nominees, framed-image control và additive embedding null. Đã loại cấu hình; không đảo dấu score, tune layout/font, fusion hoặc chạy TU để cứu kết quả.

Đối chứng cộng embedding rồi normalize là cần thiết vì vector chuẩn hóa có thể tạo interaction hình học ngay cả khi nội dung cộng tuyến tính. Kết quả không cung cấp bằng chứng rằng phần interaction riêng của mô hình giúp phân biệt khái niệm cho SBIR. Không suy rộng sang mọi bố cục hoặc mọi tương tác chữ–hình, và không gọi factorial subtraction là novelty mới.

[Báo cáo](TYPOGRAPHIC_RESULTS_VI.md), [verification](results/typographic-interaction/verification.json). Replay AP/P của cả năm điều kiện khớp 0 ở hai split; nominees/support khớp. Blank interaction sai số <6,86e-7, permutation 0, singleton posterior <1,17e-6. Parameters giữ nguyên hash, toàn bộ modules eval, inference_mode và requires_grad false. Không optimizer/gradient/training. Source/evidence hashes khớp local với nguồn đã chạy trên Kaggle. Commit kết quả `c62f17a`.

## Đối chiếu prior art tiếp theo

[FreeCP, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf) có cạnh tranh lớp qua region verification và mô tả Vicuna; nhánh freecp-redundancy-sbir đã có adaptation không LLM với kết quả âm. Không gọi việc đổi tên cùng họ thành research gap mới.

[Tip-Adapter](https://arxiv.org/abs/2207.09519) dùng cache few-shot có nhãn; nhánh không fine-tune của bài vẫn không đồng nghĩa với protocol zero-label gallery hiện tại. [TIE](https://arxiv.org/abs/2610.32407) nhắm điều khiển semantic trong text-to-image generation; không phải bằng chứng retrieval sketch-photo và không đưa diffusion checkpoint mới vào phiên.

Các nguồn này là prior art liên quan, không phải các baseline vừa tái lập. Hướng kế tiếp chưa được khóa. Goal vẫn active; không thay mục tiêu contribution bằng việc hoàn thành tập hợp kết quả âm, không đánh dấu complete hoặc blocked.
