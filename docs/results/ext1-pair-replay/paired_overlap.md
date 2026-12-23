# Mức cùng chiều và biên độ giữa ba cách đọc

[Đảo chiều bản vẽ cùng nguồn](paired_symmetry.md) · [Ghép AP](paired_matched.md) · [Trùng lỗi](paired_inversions.md)

`research/weight-moment-null` trên `e04f01ef`. CPU trên dữ liệu T4, Sketchy Ext‑1 phát triển. [Kế hoạch](paired_overlap-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_overlap_report.py) · [Kết quả](paired_overlap.txt) · [So sánh có chọn nhóm](paired_failure.md)

Tính chênh AP theo cùng chiều cho mỗi cặp vẽ cùng nguồn. Khi R, B1 và W0 cùng dấu, phần chung bằng độ lớn nhỏ nhất, các cặp khác bằng 0. Cân đều nguồn trước khi chia tổng phần chung cho tổng độ chênh tuyệt đối của R. Cặp không được chọn theo độ khó hoặc AP.

Trong 35.852 cặp từ 2.499 nguồn, chênh tuyệt đối trung bình của R là 21,51 điểm AP, phần chung 11,47. Tỷ lệ 53,31% [46,54, 59,65] so với 17,66% ở 256 lần hoán vị đồng thời B1 và W0 trong nguồn. Chênh lệch 35,65 [30,48, 40,70] điểm phần trăm. Giữ số ô phẳng bằng nhau còn 2.225 cặp từ 1.389 nguồn, tỷ lệ 53,01% [46,49, 59,17]. Cả hai đều trượt tiêu chí cận dưới vượt một nửa. 5.000 bootstrap ghép 25 lớp, seed 42. Chưa đo mức trùng cặp photo xếp sai.
