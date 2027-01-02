# Cho mỗi từ chọn patch mạnh nhất làm giảm mAP

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP cosine | 69,16 | 64,69 |
| P376 | 76,44 | 75,32 |
| Max xác suất Q và 49 patch | 63,69 | 59,26 |
| Max xác suất Q và FP | 78,30 | 70,78 |
| Max logit trước softmax | 76,44 | 75,33 |

**Dừng.** So P376, phương pháp chính giảm 12,75 / 16,06. Cứu 373 / 214 truy vấn trắng nhưng làm mất 594 / 1.586 truy vấn khác. Cận chọn theo nhãn giữa hai bảng chỉ tăng 2,64 / 4,01.

[Thiết kế](LOCAL_ENVELOPE_PROTOCOL.md) · [Mã 135e5dae](patchstudy/local_envelope.py) · [Ext-1](patchstudy/local_envelope_1.json) · [Ext-2](patchstudy/local_envelope_2.json)
