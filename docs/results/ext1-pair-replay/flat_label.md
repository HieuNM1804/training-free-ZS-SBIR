# Ô phẳng mang tín hiệu phân lớp, phép thử trên bản vẽ lại chưa qua

[Kế hoạch](flat_label-plan.md) · [GPU](../../../experiments/ext1_pair_replay/flat_label.py) · [CPU](../../../experiments/ext1_pair_replay/flat_label_report.py) · [Dữ liệu](flat_label.npz) · [Thống kê](flat_label.txt)

Sketchy Ext‑1 phát triển, Kaggle T4, nhánh `research/sketch-constant-response` từ `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chỉ chẩn đoán. Loại nguồn khỏi trung bình tham chiếu khi chiếu lên hướng lớp, giữ nguyên gallery lúc đánh giá. Mỗi nguồn một phiếu. Bootstrap 25 lớp, 5000 lần seed 42, giữ nguyên các hướng tham chiếu.

Phần theo lớp của thông điệp ô phẳng có hình chiếu +0,00898 [0,00546, 0,01288], dương ở 22/25 lớp. Phần chung khác 0 chưa rõ. Vì vậy, phép trừ dùng trong [MVP](flat_origin.md) lấy đi cả một phần chênh lệch điểm giữa ảnh cùng lớp và ảnh khác lớp trước chuẩn hóa. Đây là biên tuyến tính, không phải mAP.

Trong 35.852 cặp cùng nguồn, hệ số góc giữa thay đổi hình chiếu ô phẳng và thay đổi hình chiếu sketch là 0,00983 [−0,00130, 0,02142]. Với 2.225 cặp có cùng số ô phẳng, hệ số là 0,00578 [−0,00630, 0,01869]. Giữ chuẩn chia theo nguồn cũng cho khoảng chứa 0. Khi hình chiếu ô phẳng lớn hơn, phần thay đổi AP do dịch điểm giữa các lớp giảm lần lượt 2,074 và 2,149 điểm. Hình chiếu và thay đổi này dùng chung thông điệp có dấu trừ nên có quan hệ cơ học. Không đủ chứng cứ giải thích biến thiên chất lượng bản vẽ bằng ô phẳng. Không phát triển thêm nhánh cho MVP đã loại.
