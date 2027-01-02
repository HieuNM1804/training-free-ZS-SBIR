# Một đối thủ mạnh đủ làm mất phần lớn lợi thế

**Hậu kiểm có nhãn**, mAP hai chiều trên nửa photo chưa dùng chọn từ.

| Nhóm giữ lại | Ext-1 | Ext-2 |
|---|---:|---:|
| P376 cùng nửa | 76,47 | 74,68 |
| Đúng | 96,63 | 97,11 |
| Đúng và lớp sai ngẫu nhiên | 93,01 | 93,66 |
| Đúng và đối thủ mạnh nhất | 82,66 | 78,74 |
| Dự đoán đầu | 76,76 | 68,08 |
| Hai dự đoán đầu | 77,11 | 72,59 |

Nếu chỉ sửa ngẫu nhiên lỗi dự đoán đầu và giữ mọi quyết định đúng, cần sửa 23,73 / 39,96% lỗi để hơn P376 5 điểm. Hai dự đoán đầu chứa lớp đúng ở 35,87 / 41,49% sketch P376 dưới 50.

[Khóa](TARGET_AMBIGUITY_PROTOCOL.md) · [Mã](patchstudy/target_ambiguity.py) · [Ext-1](patchstudy/target_ambiguity_1.json) · [Ext-2](patchstudy/target_ambiguity_2.json)
