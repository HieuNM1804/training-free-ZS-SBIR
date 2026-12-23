# Đảo chiều hai bản vẽ để tách phần do chênh lệch trọng số

Sketchy Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, CPU trên dữ liệu Tesla T4. [Kế hoạch](paired_symmetry-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_symmetry_report.py) · [Kết quả](paired_symmetry.txt) · [Dữ liệu ghép](paired_matched.md)

Gọi Dᵢⱼ là mức giảm trùng lỗi giữa B1 và W0 khi đổi bản vẽ i sang j trên cặp photo mà R xếp sai với i, Lᵢ = 1−APᵢ của R. Đẳng thức LᵢDᵢⱼ+LⱼDⱼᵢ = (Lᵢ+Lⱼ)(Dᵢⱼ+Dⱼᵢ)/2 + (Lᵢ−Lⱼ)(Dᵢⱼ−Dⱼᵢ)/2 tách phần đối xứng khỏi tương tác giữa chênh tổn thất và chiều thay. Chia tổng cho tổng L cùng trọng số, mỗi bản vẽ chia đều cho các bản còn lại cùng nguồn.

Trên 35.852 cặp, mức giảm 15,186 điểm phần trăm gồm 7,239 [4,817, 10,081] điểm đối xứng và 7,946 [6,477, 9,777] điểm tương tác. Hiệu 0,707 [−2,835, 4,250] không đủ để kết luận phần nào lớn hơn. Đổi cả hai photo trong lớp tương ứng vẫn còn 5,087 [3,540, 6,798] điểm đối xứng. Cả hai hiệu ứng đối xứng dương ở 25/25 lớp. Bootstrap 5.000 lượt ghép 25 lớp truy vấn, seed 42.

Nếu bỏ hẳn trọng số L và cân đều nguồn, hiệu ứng còn 4,359 điểm. Nếu còn giới hạn chênh AP ở cả ba hệ dưới hoặc bằng 5 điểm, hiệu ứng còn 1,612 điểm. Điều kiện sau chỉ bao phủ 21,60% tổn thất R. Không chuyển các tỷ lệ này thành điểm mAP có thể thu hồi.
