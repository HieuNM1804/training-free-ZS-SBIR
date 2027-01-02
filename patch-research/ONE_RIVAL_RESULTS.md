# Một từ chưa đại diện được lớp gây nhầm

**Chẩn đoán dùng nhãn.** Với từng sketch, cho chọn tối ưu một nhóm đưa xuống cuối hoặc giữ nguyên.

| P376 bốn bản | Ext-1 | Ext-2 |
|---|---:|---:|
| Gốc bốn bản | 78,62 | 78,90 |
| Một lớp sai | 84,09 | 88,40 |
| Một từ đứng đầu photo, thuộc top 32 sketch | 79,44 | 81,23 |
| Một từ khi photo chỉ xét top 32 sketch | 81,32 | 83,07 |

Dừng cách hạ một nhóm theo từ. Ngay cả chọn bằng đáp án, Ext-1 chỉ tăng 4,88 điểm so P376 gốc 76,44. Không suy rộng cho nhóm khác.

[Thiết kế](ONE_RIVAL_PROTOCOL.md) · [Mã 68cee953](patchstudy/one_rival.py) · [Ext-1](patchstudy/one_rival_1.json) · [Ext-2](patchstudy/one_rival_2.json)
