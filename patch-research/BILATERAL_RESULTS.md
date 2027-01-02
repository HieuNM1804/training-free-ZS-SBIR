# Đếm vị trí khớp không giúp nhận ra ảnh đúng

Trong top 200, giữ 8.381 / 10.684 sketch có đủ hai chiều xếp hạng, 319.264 / 545.747 cặp liền hạng. Tỷ lệ phân biệt đúng (%).

| Chọn ảnh có giá trị lớn hơn | Ext-1 | Ext-2 |
|---|---:|---:|
| Số đích photo | 45,11 | 48,48 |
| Số đích sketch | 44,02 | 44,02 |
| Số cặp chọn nhau | 43,94 | 46,44 |
| Giảm cosine trung bình khi bỏ từng patch sketch chọn nhau | 60,11 | 57,82 |
| Tương tự phía photo | 45,81 | 44,80 |

Dừng hướng đếm. Ở hạng 201–1000, hàng cuối đảo chiều thành 59,06 / 54,51%. Chưa suy ra tăng mAP.

[Thiết kế](BILATERAL_PROTOCOL.md) · [Đo](BILATERAL_CHECKS.md) · [Mã eb5f2e58](patchstudy/bilateral_diag.py) · [Ext-1](patchstudy/bilateral_diag_1.json) · [Ext-2](patchstudy/bilateral_diag_2.json)
