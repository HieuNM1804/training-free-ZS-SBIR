# Các kênh truy vấn có gặp khó trên cùng bản vẽ?

[Đối chiếu R, B1 và W0 trên mọi cặp vẽ cùng nguồn](paired_overlap.md)

Sketchy Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, CPU trên dữ liệu Tesla T4. [Kế hoạch](paired_failure-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_failure_report.py) · [Kết quả](paired_failure.txt) · [Năm trạng thái](radial_direction.md)

Có 2.032 bản vẽ từ 1.070 ảnh nguồn sai lớp ở cả năm trạng thái. Nhóm này đạt 22,80 mAP với R, 17,65 với B1 và 30,65 với W0. W0 hơn R 7,85 [2,63, 12,39] điểm. Chỉ dùng các đường văn bản để chẩn đoán.

Ghép với một bản vẽ khác đúng lớp ở trạng thái cuối, cân đều ảnh nguồn. Bảng là chênh AP của bên đúng cuối trừ bên sai cả năm, đơn vị điểm. Bootstrap ghép 25 lớp, seed 42, 5.000 lượt.

| Điều kiện | Cặp | Nguồn | R | B1 | W0 |
|---|---:|---:|---:|---:|---:|
| Cùng nguồn | 5.903 | 1.016 | 54,04 | 54,63 | 47,63 |
| Cùng nguồn và cùng số ô phẳng | 394 | 307 | 53,98 | 52,79 | 46,90 |
| Bên kia đúng cả năm | 2.544 | 736 | 60,40 | 62,32 | 51,63 |

Chênh ở W0 nhỏ hơn ở R 6,41 [0,38, 12,41] điểm khi cùng nguồn. Cả B1 và W0 đều có chênh lớn hơn nửa mức của R trong cả ba điều kiện. Định nghĩa nhóm đã dùng nhãn và đầu đọc có liên hệ với R. Không suy ra 54 điểm là mức có thể thu hồi hay do một lớp mạng cụ thể gây ra.
