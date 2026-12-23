# Cận AP của W0 khi thay khối lượng từ đứng đầu

[Kế hoạch và chứng minh](word_exact-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/word_exact.py) · [Kiểm tra và bootstrap](../../../experiments/ext1_pair_replay/word_exact_report.py) · [Dữ liệu](word_exact.npz) · [Số liệu](word_exact.txt) · [Đối chiếu lấy mẫu](word_vote.md)

Sketchy Ext‑1 phát triển, 17/12/2026. Kaggle Tesla T4 trên `research/sketch-gate-divergence`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Đối chứng nhánh từ vựng W0, không đưa vào pure visual. Giữ nguyên 14.179 sketch và 17.100 photo. Không tìm hệ số.

Đếm 7.557.292.772 cặp sai đứng trước đúng theo thứ tự W0. Với H là đóng góp của từ đầu sketch và R là phần còn lại, mất 10,589 điểm khi cả H và R đều thích ảnh sai, 4,280 khi chỉ H thích ảnh sai, 10,544 khi chỉ R thích ảnh sai. Có 1.000 cặp cả hai hiệu âm và 40 cặp có hòa khi tính lại thành phần với float64. Sai số lớn nhất so với chi phí AP gốc theo từng sketch là 1,34 × 10⁻¹⁴ hoặc nhỏ hơn. Lấy mẫu cả hai seed trước đây lệch dưới 0,005 điểm cho từng nhóm. Có 14.178/14.179 sketch có cặp sai theo cả hai chiều xung đột.

Cho phép chọn hệ số riêng cho từng sketch với điểm tH+(1−t)R. Cận trên mAP theo cả đoạn là 82,792 và sau khi chia đôi là **80,901**. Vậy còn mất ít nhất 19,099 điểm [13,685, 25,815] ngay cả với quyền chọn đó. So với W0 74,587, mức tăng có thể có bị chặn trên bởi 6,314 điểm [4,435, 8,621]. Khoảng 95% lấy lại cụm lớp 5.000 lần với seed 42 và gallery cố định. Cận có thể lỏng vì các cặp có thể đổi thứ tự ở những giá trị t khác nhau. Đây là giới hạn toán học cho điểm lý tưởng, không phải kết quả thực nghiệm của một thuật toán. Không suy ra rằng mốc 75 khả thi hoặc bất khả thi.
