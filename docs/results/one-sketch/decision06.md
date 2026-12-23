# P06 — Bố cục sketch và từ dự đoán

500 sketch phát triển, 25 lớp, 17.100 photo. P06 dùng lại mẫu của P04 và P05 nên không xác nhận độc lập. Đối chiếu pilot06.md và pre.json. Bootstrap ghép 10.000 lần theo lớp, seed 42.

| Cách xếp | mAP@all | mAP@200 | P@100 | Ảnh đúng@200 |
|---|---:|---:|---:|---:|
| CLIP | 29.6425 | 41.6073 | 40.7000 | 82.4020 |
| Z | 76.4887 | 83.7647 | 83.1100 | 164.4880 |
| query | 77.3159 | 84.5997 | 84.0000 | 166.1420 |
| sym | 77.5643 | 84.6037 | 84.0400 | 166.2960 |
| layout | 77.6016 | 84.5624 | 83.9540 | 166.2120 |
| reverse | 45.4774 | 52.8908 | 51.3160 | 101.0160 |
| perm | 77.6920 | 84.4586 | 83.8920 | 166.0520 |
| vcd | 77.1773 | 81.5291 | 80.9560 | 161.1160 |
| diff | 76.9356 | 84.5772 | 83.9980 | 166.1200 |
| null | 12.5151 | 15.8154 | 14.0780 | 26.8620 |
| visual_diff | 56.8292 | 73.5633 | 72.3660 | 138.5680 |
| blank | 77.6407 | 84.6391 | 84.0760 | 166.4240 |

Layout so với sym: +0.0373 điểm [-0.1001, +0.1639], -0.084 ảnh. 360 sketch tăng, 140 giảm. Số lớp tăng/giảm: 17/8. Bỏ từng lớp: từ +0.0145 tới +0.0728. Số cặp đúng–sai được sửa 13170037, làm hỏng 13786182. Ảnh đúng vào 387, ra 429. Đóng góp vào chênh AP toàn bảng từ vị trí ≤200 là +0.0012 điểm, phần sau là +0.0361 điểm. Phân rã dùng topk(N); topk(200) chấm riêng.

Loại: không vượt đồng thời các đối chứng đã đăng ký về AP và số ảnh đúng hoặc không đạt kiểm tra chênh lệch và số cặp. Không chỉnh hệ số hậu nghiệm.

Chạy lại với worker mới theo thứ tự đảo trừ sketch đầu: chênh lớn nhất AP, AP@200, P@100 và số ảnh đúng bằng 0. Tỷ lệ loại ảnh sai trong nhóm còn xuất hiện ở bản phá bố cục: 129/834 (15.468%), nhóm còn lại 354/16018 (2.210%). So sánh mô tả gộp, không coi hai nhóm có cùng độ khó. Chưa đối chiếu vector điểm qua hai lần khởi động. Xem replay/plan.md và sq_go06r/verified.json.
