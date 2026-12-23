# Một từ điển CLIP duy nhất

22/12/2026 · `research/z-without-open-images` trên `4922e206` · [Kế hoạch](role_zminus-plan.md) · [GPU từ điển CLIP](../../../experiments/ext1_pair_replay/role_zsingle.py) · [GPU loại 601 cột](../../../experiments/ext1_pair_replay/role_zminus.py) · [N](role_zsingle.npz) · [E](role_zminus.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_zminus_report.py) · [Bootstrap](role_zminus.txt).

Chốt N. Lấy 32.875 từ chữ thường đơn token của CLIP, kể cả 355 từ tình cờ trùng tên Open Images. Cùng từ điển cho hai mẫu câu. Từng ảnh dùng CLS gốc và softmax của 100 lần cosine với văn bản. Lấy tích vô hướng giữa hai phân bố. Không cần B1. Mã hóa lại toàn bộ văn bản từ checkpoint, đọc CLS đã lưu. AP và P@100 khớp từng truy vấn với lượt N cũ. Đủ 14.179 sketch và 17.100 photo Ext‑1, giữ bản trùng.

| Cấu hình | mAP@all | P@100 |
|---|---:|---:|
| B1 |68,803|73,711|
| W₀ |74,587|76,090|
| B1 × W₀ |74,668|76,966|
| E, bỏ 601 cột và tính lại softmax |66,724|72,818|
| N, chỉ tokenizer CLIP |75,101|80,403|

N hơn E 8,377 [3,932, 13,395] điểm vì E loại luôn 355 từ trùng. N hơn B1 6,298 [2,152, 11,113] nhưng chỉ hơn B1 × W₀ 0,433 [−3,735, 5,486], thắng 8/25 lớp. Chưa vượt ngưỡng giữ phương pháp. N là đối chứng. Thay cả từ điển lẫn cách so với B1 nên chưa quy mức tăng cho cơ chế.

[Z cũ](../z-transfer/README.md) đạt 78,014. Từ N sang hợp đều chỉ tăng 0,089 [−0,240, 0,484]. Chia prior 50/50 và hiệu chỉnh tích tăng tiếp 2,824 [0,616, 4,946]. Hai cấu hình đó chỉ lưu làm lịch sử. Chưa có số chuyển giao của N ở lượt này.
