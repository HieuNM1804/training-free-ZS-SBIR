# Lọc cặp hòa thay đổi kết luận

Hậu kiểm trên `ext_`. Ghép cùng tọa độ và chỉ so khi AP phân biệt ở cả hai miền và cả hai mức cắt. Đơn vị là điểm phần trăm ưu tiên đúng patch trên sketch trừ photo.

| 49 patch | Ext-1 | Ext-2 |
|---|---:|---:|
| Query gốc @all | −1,85 | −1,10 |
| Query FP @all | −0,29 | +0,19 |
| Query gốc @200 | −4,19 | −2,97 |
| Query FP @200 | −2,29 | −0,82 |

Với FP, cả bốn CI 95% chứa 0. Chưa quy lỗi riêng cho sketch. Ở @200, tỷ lệ cặp hòa sketch / photo là 21,02 / 6,82% và 26,21 / 9,69%.

[Thiết kế](ROUTING_CUTOFF_PROTOCOL.md) · [Mã 79042bc1](patchstudy/routing_cutoff.py) · [Ext-1](patchstudy/routing_cutoff_1.json) · [Ext-2](patchstudy/routing_cutoff_2.json)
