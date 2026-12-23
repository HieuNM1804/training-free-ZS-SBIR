# Photo nhận ưu tiên giống nhau từ nhiều lớp sketch

18/12/2026 · research/photo-output-normalization · e04f01ef · T4 · Ext‑1 phát triển · [Thiết kế](role_sharedwrite-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_sharedwrite.py) · [CPU](../../../experiments/ext1_pair_replay/role_sharedwrite_report.py) · [Số liệu](role_sharedwrite.txt) · [Dữ liệu](role_sharedwrite.npz)

Giữ sketch q ở CLS cuối. Với d là thay đổi photo chuẩn hóa qua MLP cuối, tách qᵀd = mᵀd + (q−m)ᵀd. Đo AP của hai thành phần theo cả hai thứ tự can thiệp. RGB chuẩn, giữ ảnh trùng. Dùng m trung bình 24 lớp khác chỉ ở chẩn đoán sau truy hồi. Đối chứng m độc lập là CLS chạy qua mạng không có patch ảnh. Bootstrap ghép 25 lớp 5.000 lần seed 42, giữ cố định tham chiếu và gallery.

| Tham chiếu | Tác dụng chung (mAP) | Phần còn lại (mAP) |
|---|---:|---:|
| 24 lớp khác |−8,696 [−10,908, −6,479]|+3,298 [1,668, 5,105]|
| CLS cô lập |−9,776 [−12,119, −7,393]|+4,378 [2,733, 6,126]|

Tương quan theo gallery giữa hai phần chung là 0,932, dao động 0,931 đến 0,934 trên 25 tập lớp tham chiếu chồng lấn. Phần chung âm ở cả hai thứ tự. Bỏ riêng phần chung dự báo từ CLS cô lập cho 39,320 so với 30,161, còn xa ngưỡng 71,39. Chỉ định vị được tác dụng đối với hiệu MLP ở cosine CLS. Không suy ra phải xóa cả hướng CLS trong những mô tả khác. [Đối chứng thay attention](route_offset.md) từng cho kết quả khác.
