# Giảm được phần chung nhưng chưa đủ đổi thứ hạng

[Kế hoạch và chẩn đoán](cap_gain-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/cap_gain.py) · [Bootstrap CPU](../../../experiments/ext1_pair_replay/cap_gain_report.py) · [Dữ liệu](cap_gain.npz) · [Kết quả](cap_gain.txt)

Ext‑1 phát triển, 14.179 sketch, 17.100 photo gồm mọi bản trùng. `research/shared-token-gain`, e04f01ef40504c31c564b8cfdf6853175ac83488, Kaggle Tesla T4. Không ảnh seen, không thống kê gallery trong biểu diễn. Biến đổi riêng sketch từ trọng số CLIP, giảm 270/512 hướng. Sai số kiểm tra 2,28 × 10⁻¹¹ hoặc thấp hơn.

mAP 69,977, P@100 77,551. Chênh AP so với zero-data +0,818 [0,437, 1,211] với 19/25 lớp tăng, so với lịch sử +0,588 [−2,361, 3,764] và so với Gram −1,206 [−2,622, 0,276]. Tỷ số năng lượng tâm trên năng lượng giữa lớp trong không gian điểm giảm từ 0,26844 xuống 0,23665. Năng lượng tâm giảm 17,3% nhưng giữa lớp cũng giảm 6,2%. Tín hiệu chung và nội dung lớp cùng có mặt ở các hướng được khuếch đại. Kết quả không chứng minh mọi phần giảm đến từ lọc nhiễu. Loại theo ngưỡng 71,39. Không sửa bộ lọc.
