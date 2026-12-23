# Moment bậc một theo độ dài đóng góp của patch

[Đổi vai trò của cùng photo](radial_roles.md) và [kiểm tra precision khi ảnh đúng](radial_positive.md) cho thấy cả hai nhóm đều tăng.

[Phân rã theo thứ hạng](radial_crossing.md) cho thấy 2,931 trong 3,367 điểm tăng liên quan tới ảnh sai thường gây nhầm ở các lớp khác.

18/12/2026 · Sketchy Ext‑1 phát triển · `research/radial-patch-moment` trên `e04f01ef` · Tesla T4. [Kế hoạch](radial-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/radial_report.py) · [Dữ liệu](radial.npz) · [Kết quả](radial.txt)

[Giữ thứ tự đóng góp](mass_energy.md) có lợi trong phép chuyển G sang C ở photo. [Dãy độ lớn](mass_profile.md) của R có Hellinger bình phương trung bình tới C bằng 0,00322 so với 0,06808 của G. R gần C hơn G ở 99,94% photo. Thay G bằng R = Σ mᵢmᵢᵀ/‖mᵢ‖ trên cả hai miền, quy ước số hạng 0 bằng 0. mᵢ đã nhận trọng số attention của từng head. Giữ nguyên căn có dấu từng phần tử, chuẩn Frobenius, một tích vô hướng. Không siêu tham số mới. Kiểm tra tách mỗi vector cùng hướng theo tỷ lệ 1/4 và 3/4 ngay ở đại số gộp. Đây không phải biến đổi ảnh.

| Sketch, photo | mAP | P@100 | Chọn đúng nguồn (%) |
|---|---:|---:|---:|
| C, G | 70,030 | 77,114 | 60,648 |
| C, C | 72,041 | 77,670 | 61,997 |
| C, R đối chứng | 72,608 | 77,942 | 62,331 |
| R, R ứng viên | 72,526 | 78,078 | 62,376 |

So với CC, RR tăng 0,485 [0,127, 0,846] mAP và 0,378 [0,235, 0,537] điểm phần trăm chọn đúng nguồn. Thay photo đóng góp +0,567 [0,401, 0,747] mAP. Thay tiếp sketch −0,082 [−0,357, 0,179]. Hai đối chứng CG và CC tái lập theo từng truy vấn. Chọn nguồn đo tỷ lệ thắng khi so với 99 nguồn cùng lớp, mỗi nguồn có trọng số như nhau. AP tính theo truy vấn trên đủ 17.100 ảnh.

RR tăng 3,367 [2,334, 4,369] so fixed-prefix zero-data, 3,137 [0,470, 6,031] so mốc 69,389 đã dùng 4.096 ảnh seen và 3,723 [−0,638, 8,886] so B1 Ext‑1. Bootstrap 25 lớp truy vấn, 5.000 lượt seed 42, giữ nguyên gallery, chưa hiệu chỉnh nhiều giả thuyết. Chưa có đánh giá độc lập.

## Giới hạn về tính mới

Phép đổi biến g(m) = m / √‖m‖ cho R = Σ g(m)g(m)ᵀ thuộc họ [generalized spatial sign covariance](https://arxiv.org/abs/1805.01417) khi đặt tâm tại 0. Tính tuyến tính theo độ dài giúp giải thích vì sao cần thay đổi bậc ở đầu đọc CLIP. Bản thân phép biến đổi có tiền lệ. Chưa đủ chứng cứ về đóng góp mới ở mức hội nghị. Đặc trưng 131.328 số cho mỗi ảnh, ngân hàng photo float32 khoảng 8,37 GiB. Xem [phân tích lỗi còn lại](radial_loss.md).
