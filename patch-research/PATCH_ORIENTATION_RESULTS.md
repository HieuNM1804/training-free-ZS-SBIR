# Quan hệ trong nhóm chưa xác định chiều tốt

Giữ nguyên cosine giữa mọi patch, góc với FP và trung bình. Trên 14.179 / 10.368 sketch không hòa hạng 2–3 ở cả ba điều kiện, đo tỷ lệ ghép hai patch tốt vào cùng cặp.

| Tỷ lệ (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| Thật | 49,55 | 48,37 |
| Xoay ngẫu nhiên | 44,33 | 43,62 |
| Đảo dấu | 49,53 | 49,05 |

Thật trừ đảo dấu +0,01 / −0,68 điểm phần trăm. Hai CI 95% chứa 0. Dừng dùng độ giống nội cặp để chọn. Khi biết phía tốt, hướng thật hơn đảo dấu 0,27 / 0,21 mAP toàn tập.

[Thiết kế](PATCH_ORIENTATION_PROTOCOL.md) · [Mã 24bf789d](patchstudy/patch_orientation.py) · [Ext-1](patchstudy/patch_orientation_1.json) · [Ext-2](patchstudy/patch_orientation_2.json)
