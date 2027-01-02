# Hướng từ cải thiện cách gộp yếu nhưng chưa vượt FP

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| P376 | 76,44 | 75,32 |
| Chọn phía rồi tối đa cosine thấp nhất | 68,51 | 64,08 |
| Giữ phía gốc | 64,70 | 61,97 |
| Đảo phía | 61,50 | 59,06 |
| Tráo dấu | 67,36 | 63,59 |
| Trung bình sau chọn | 68,78 | 64,05 |

Δ so FP −0,65 [−1,66, 0,32] / −0,61 [−2,20, 0,92]. Kém P376 7,93 / 11,24. Dừng. Sai số chấm lại từ pixel dưới 0,000002.

[Khóa](SIGNED_CAP_PROTOCOL.md) · [Mã c9f3f4dc](patchstudy/signed_cap.py) · [Ext-1](patchstudy/signed_cap_1.json) · [Ext-2](patchstudy/signed_cap_2.json)
