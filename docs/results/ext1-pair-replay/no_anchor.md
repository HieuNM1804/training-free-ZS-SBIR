# Không có photo đúng lớp nào cùng từ đứng đầu với sketch

[Kế hoạch](no_anchor-plan.md) · [Mã](../../../experiments/ext1_pair_replay/no_anchor_report.py) · [Số liệu](no_anchor.txt) · [W0](word_collision.md) · [Gram](gram_common.md)

Sketchy Ext‑1 phát triển, kết quả T4 trên `research/shared-token-gain` nền e04f01ef40504c31c564b8cfdf6853175ac83488. Chỉ dùng nhãn sau đánh giá. Đây là thống kê theo từ đứng đầu do CLIP tự dự đoán trên mỗi ảnh. Không diễn giải là tên đúng hoặc sai theo người.

Có 3.593/14.179 sketch thiếu từ ở lớp đúng. Nhóm này đóng góp 14,734/25,413 điểm mất của W0. Trong đó 3.217 sketch có từ xuất hiện ở ít nhất một photo khác lớp. Với 1.501 nguồn có cả hai kiểu bản vẽ, chênh AP có hỗ trợ trừ không hỗ trợ là 33,54 [28,09, 39,30] với W0, 34,21 [28,83, 40,16] với Gram, 37,51 [31,47, 44,38] với F và 43,00 [36,29, 49,98] với B1. Tất cả dương 25/25 lớp.

Chênh W0 so với Gram là −0,67 [−3,08, 1,49]. Loại ảnh nguồn khỏi phép đếm hỗ trợ sau đánh giá cho −0,67 [−3,08, 1,48]. Chênh W0 so với B1 là −9,46 [−12,45, −6,47]. Cùng bản vẽ có thể gây khó cho hai đầu đọc dù Gram không sử dụng từ. Chưa chứng minh lỗi do từ chi phối hoặc hai phương pháp tương đương. Nhóm không có từ ở đâu chỉ có 305 nguồn đủ ghép, 24 lớp.
