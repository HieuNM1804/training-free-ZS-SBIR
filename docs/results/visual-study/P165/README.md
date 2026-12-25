# P165 · Ưu tiên chung trên ba triệu cặp photo khác lớp

Giữ 100 nguồn mỗi lớp. x và y là biên đúng trung bình từng lớp theo hai chiều. D bằng nửa hiệu hai biên, F bằng hiệu điểm hai ảnh lấy trung bình trên 23 lớp còn lại. Báo 100 × (1−Σ(D−F)²/ΣD²). Không chỉnh hệ số. Đo sau chấm, giữ tham chiếu cố định, bootstrap ghép 25 lớp 10.000 lượt, trọng số tích hai đầu.

|Đầu đọc|F giải thích [CI95]|Cả hai biên trung bình đúng|
|---|---:|---:|
|CLIP|89,79 [85,48, 93,08]|68,24%|
|NP|37,43 [17,23, 51,30]|97,40%|
|FP|12,54 [−26,18, 36,05]|98,53%|
|Psham|4,71 [−37,04, 31,02]|98,49%|

Cả ba dự đoán qua. Trên 952.066 cặp xung đột CLIP, F giải thích lần lượt 95,76%, 50,58% và 25,76% ở CLIP, NP và FP. Trên 44.905 cặp xung đột Psham, F giải thích 31,50% [16,78, 44,18] ở Psham. Còn 2.235.039 cặp trong kiểm tra dấu bảo thủ. F giải thích 89,20% ở CLIP và 2,61% ở Psham. Cận chỉ bảo đảm dấu hai biên và tổng sau bỏ sketch nguồn, không tính lại được độ lớn. P166 kiểm tra liên hệ với AP từng truy vấn trên gallery đầy đủ.

[Khóa](plan.md) · [Kết quả](decision.json)
