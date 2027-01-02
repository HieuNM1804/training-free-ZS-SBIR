# FP phân biệt được một phần lỗi lớn của P376

Giữ nguyên hai photo và tỷ số điểm P376 bốn bản gần bằng nhau. Với hai sketch cần đáp án ngược nhau, P376 chọn cùng photo.

| FP bốn bản | Ext-1 | Ext-2 |
|---|---:|---:|
| Nhóm ghép | 10.647 | 16.381 |
| Sửa đúng / giữ đúng (%) | 34,24 / 83,04 | 31,40 / 78,42 |
| Trung bình (%) | 58,64 [55,23–63,12] | 54,91 [52,82–57,90] |
| Ghép đúng theo tổng (%) | 75,04 | 62,58 |

**Chẩn đoán, không phải mAP.** Ghép theo tổng cần hai sketch, chỉ dùng hậu kiểm. Hạng photo dưới vẫn lệch. Bước tiếp theo cần phát hiện ưu tiên riêng của photo chỉ từ một cặp.

[Thiết kế](MATCHED_MARGINS_PROTOCOL.md) · [Mã f810f1d3](patchstudy/matched_margins.py) · [Ext-1](patchstudy/matched_margins_1.json) · [Ext-2](patchstudy/matched_margins_2.json)
