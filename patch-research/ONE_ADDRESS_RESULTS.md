# Một địa chỉ 8 bit giữ được bao nhiêu mAP?

[Giao thức c6900696](ONE_ADDRESS_PROTOCOL.md) · [Mã bfca7484](patchstudy/address_precise.py) · [Ext-1](patchstudy/address_precise_1.json) · [Ext-2](patchstudy/address_precise_2.json)

**Mỗi sketch chọn đúng một trong 256 thứ hạng cố định.** Chọn theo khả năng bảo toàn hiệu điểm giữa các photo đạt 83,42 và 76,95, vượt FP +14,26 [10,82, 17,98] và +12,26 [7,79, 16,87]. Kém QG đầy đủ 0,62 / 0,71. Chỉ lưu các thứ hạng dùng ID photo uint16 sẽ tốn 8.755.200 / 6.426.624 byte, thêm bảng từ và ma trận 256 × 256 ở phía chọn. Một byte mô tả thông điệp của sketch sau mã hóa. Chưa đo chi phí phục vụ thật hay chi phí xây chỉ mục.

| Quy tắc | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| P376 | 76,44 | 75,32 |
| QG đầy đủ | 84,05 | 77,65 |
| Tích vô hướng 256 từ | 84,22 | 77,49 |
| Một từ điểm sketch cao nhất | 78,74 | 70,32 |
| Một từ đóng góp tổng điểm lớn nhất | 82,24 | 75,43 |
| Chỉ đường chéo | 82,20 | 76,46 |
| Khớp điểm, không trừ tâm | 83,40 | 76,91 |
| Khớp hiệu điểm | 83,42 | 76,95 |
| Dùng đủ từ sketch để chọn một trong 256 | 83,41 | 77,14 |
| Trần có nhãn thật, chỉ chẩn đoán | 98,47 | 99,49 |

- Chênh so với từ sketch mạnh nhất +4,68 [1,95, 7,67] và +6,63 [1,67, 11,57]. So với đóng góp tổng là +1,19 [−0,05, 2,51] và +1,52 [−1,40, 4,45]. So với đường chéo +1,22 [0,15, 2,37] và +0,49 [−1,52, 2,49]. Bỏ trừ tâm chỉ giảm 0,02 / 0,04. **Chưa đủ bằng chứng cho vai trò riêng của tương quan chéo trên cả hai split.**
- Tương quan trung vị giữa cột được chọn và điểm dùng đủ 256 tọa độ đạt 0,984 / 0,981. Thực tế dùng 139 / 147 ID. Với nhãn thật, AP tốt nhất trong 256 bảng đạt 98,47 / 99,49. Ở Ext-2, lớp saw, raccoon, bat chỉ đạt 35,21 / 37,91 / 48,93 dù có sẵn bảng trên 99 cho từng lớp. Trần không giả định sketch thực sự chỉ ra được bảng đúng.
- Thử nghiệm này dựa vào phân bố QG của gallery gồm 200 hàng xóm photo và văn bản cùng checkpoint. Cả hai split đã dùng nhiều lần. Phép chiếu bình phương tối thiểu là công cụ đã biết. [Tiền lệ trong kho](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/32ef00d6/docs/LATENT_INTENT_RANKING.md) đã cho phép chọn thứ hạng hoàn chỉnh theo giả định xác suất liên quan. Chưa kết luận đóng góp mới từ mốc 8 bit.

## Kiểm tra và tái lập

Nhánh research/sketch-one-address. [Cache như trước](LEXICAL_TRANSFER_RESULTS.md), chạy address_precise.py qua training-free.ipynb trên A100-SXM4-40GB. Lần đầu 24058ff1 dừng trước chấm AP vì sai số đẳng thức vượt ngưỡng hoặc bằng 0,00001 ở float32. Bản bfca7484 dùng float64 cho phép đổi tọa độ, softmax sketch trên bảng từ rút gọn và phép kiểm tra. QG photo và các mốc cũ vẫn tạo như trước. Đối chiếu từng sketch với cách tính trực tiếp toàn bộ điểm rồi lấy tương quan. Sai số tối đa của tương quan được chọn so với cực đại bằng 0 ở cả hai split. ID qua ép kiểu uint8. Phá hòa bằng hai hoán vị seed 42 và 43 trước xếp ổn định không làm đổi AP của quy tắc chính. Báo khoảng ghép theo lớp trên seed 42 với 10.000 lượt như trước, chưa điều chỉnh nhiều phép thử. by_class chứa số sketch và AP theo thứ tự khớp hiệu điểm, FP, P376, QG, 256 từ, từ mạnh nhất, tổng điểm, đường chéo, trần. Chưa đo TU-Berlin.
