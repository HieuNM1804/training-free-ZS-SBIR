# Kết quả thay hệ số MLP bằng phân kỳ giữa nét và giấy

[Kế hoạch](jeffreys-plan.md) · [Tương tác](interaction.txt) · [Mã tương tác](../../../experiments/ext1_pair_replay/interaction_report.py) · [MVP](../../../experiments/ext1_pair_replay/jeffreys.py) · [CPU](../../../experiments/ext1_pair_replay/jeffreys_report.py) · [Dữ liệu](jeffreys.npz) · [Bootstrap](jeffreys.txt)

Ext‑1 phát triển, nhánh `research/sketch-gate-divergence`, nền e04f01ef40504c31c564b8cfdf6853175ac83488. Kaggle offline T4. Một lượt CLIP ViT‑B/32, một cosine, không tham số tự do, không dùng dữ liệu tham chiếu ngoài ảnh trong thuật toán. Tái lập F với sai lệch lớn nhất 1,64 × 10⁻⁷. Cùng evaluator, 14.179 sketch, 17.100 photo, giữ ảnh trùng, 25 lớp.

**Loại.** 67,534 mAP và 76,386 P@100. So với 69,159 là −1,625 [−4,601, 1,130], tăng ở 14/25 lớp. So với 69,389 là −1,855 [−5,466, 1,584], tăng ở 12/25 lớp. CI bootstrap ghép cặp 5.000 lần seed 42, điều kiện trên gallery. Điểm thấp hơn ngưỡng 71,39. Chưa đủ bằng chứng mức giảm khác 0.

Dù biên thô của lớp đúng so với trung bình các lớp sai tăng từ 0,756 lên 1,457 ở mức trung bình toàn tập, chuẩn vector tăng từ 2,174 lên 4,999. Biên cosine giảm 0,04794 [−0,06296, −0,03571], giảm ở 25/25 lớp. Biên này tính trên toàn lớp, khác với đối chứng từng ô loại đúng nguồn. Chuẩn hóa query là một hệ số dương chung nên không thể làm đảo thứ hạng. Muốn giải thích AP phải đo trực tiếp thay đổi ở các vị trí xếp hạng. Không phát triển biến thể cứu điểm.
