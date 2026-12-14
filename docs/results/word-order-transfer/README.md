# Đổi từ nào hay đổi mức độ tin vào từ?

Khi đưa [CLS dùng query cố định và phân bổ lại attention](../redistribution-text-transfer/README.md) vào đồng thuận từ W trên pilot Ext-2, mAP giảm 4,762 điểm. Trên cùng một ảnh có thể giữ dãy xác suất cũ rồi gán lại cho tên từ theo thứ tự mới, hoặc giữ thứ tự và thay dãy xác suất. Cả hai phép thay riêng đều gây giảm điểm ở Ext-2.

## Đối chứng theo từng ảnh

Mỗi phía có ba yếu tố nhị phân. Chọn từ đầu bằng một trong hai cách đọc. Xếp các từ còn lại theo cách đọc thứ hai đã chọn, sau khi lấy từ đầu ra khỏi danh sách. Gán 601 xác suất đã sắp giảm dần của cách đọc thứ ba. Từng lựa chọn là gốc hoặc thay CLS. Khi bằng nhau dùng thứ tự cố định của từ điển. Mỗi cấu hình giữ **đúng tập giá trị xác suất** của cách đọc cung cấp khối lượng. Trường hợp trùng xác suất, thứ tự giữa các từ bằng nhau không ảnh hưởng điểm. Từ điển giữ nguyên 601 từ.

Đo đủ 64 tổ hợp trên hai phía, trên W và T × W. T luôn là B1 gốc k = 601, β = 30, photo gốc. Lấy trung bình thay đổi AP qua 720 thứ tự thêm sáu yếu tố. Bổ sung đối chứng theo [ZAEC](https://arxiv.org/html/2608.05945v1), khôi phục entropy cũ bằng điều chỉnh nhiệt độ chỉ khi phân bố mới có entropy thấp hơn, giữ thứ hạng mới. Dùng chia đôi trên nghịch đảo nhiệt độ, không dùng nhãn. [Sorted Teacher Logit](https://arxiv.org/html/2508.16544v1) sắp lại logit với nhãn trong chưng cất tri thức. Phép thử ở đây chuyển thứ hạng giữa hai cách đọc đóng băng trên một ảnh, không có nhãn đích hoặc mô hình học theo.

| Đối chứng trên cả hai phía | W Ext-1 / Ext-2 | T × W Ext-1 / Ext-2 |
|---|---:|---:|
| Gốc | 73,478 / 72,723 | 73,746 / 72,382 |
| Chỉ đổi toàn bộ thứ tự, giữ dãy xác suất cũ | 73,882 / 69,714 | 74,409 / 70,867 |
| Chỉ đổi dãy xác suất | 72,506 / 70,538 | 73,415 / 71,145 |
| Thay cả ba yếu tố | 73,310 / 67,961 | 74,455 / 69,909 |
| Thay CLS rồi khôi phục entropy khi giảm | 74,098 / 69,879 | 74,619 / 70,871 |

Trên W ở Ext-2, chỉ thay thứ tự làm mất 3,009 [0,541, 5,566] điểm, chỉ thay dãy xác suất làm mất 2,184 [0,509, 3,862]. Đây là hai tác động riêng từ cùng một gốc, có tương tác. Đối chứng entropy vẫn kém gốc 2,844 [0,104, 5,728]. Không thể quy toàn bộ vấn đề cho phân bố quá nhọn.

| Đóng góp sau khi tính mọi thứ tự can thiệp, W | Ext-1 | Ext-2 |
|---|---:|---:|
| Từ đầu của hai phía | +0,152 [−0,177, 0,464] | −1,378 [−2,670, −0,225] |
| Thứ tự phần còn lại | +0,430 [−1,303, 2,190] | −1,298 [−2,830, 0,143] |
| Dãy xác suất | −0,750 [−1,808, 0,493] | −2,086 [−3,660, −0,585] |

## Khi giữ nguyên photo và chỉ thay sketch

- Trên 492 sketch Ext-2 có cùng từ đầu, thứ tự đóng góp +0,032 [−1,316, 1,248] và dãy xác suất −2,411 [−3,995, −1,091]. Có 475 trường hợp entropy giảm.
- Trên 180 sketch Ext-2 đổi từ đầu, thứ tự đóng góp −6,425 [−12,946, −0,597] và dãy xác suất −0,244 [−1,471, 1,132].
- Trên 585 sketch Ext-1 giữ từ đầu, đóng góp dãy xác suất là −0,842 [−1,561, −0,028]. Với 215 sketch đổi từ đầu, khoảng của cả hai đóng góp đều chứa 0.

Các nhóm này hình thành sau can thiệp. So sánh bên trong nhóm tách hai thay đổi ở cùng ảnh, không cho phép quy nguyên nhân cho sự khác biệt giữa các nhóm. Phép chuẩn hóa theo entropy là đối chứng tham khảo. Chưa dùng bất kỳ hàng trung gian nào để tạo phương pháp hoặc lựa chọn TU.

[Phép thay](../../../tf_sbir/word_order_transfer.py) · [Đề cương và chấm](../../../experiments/word_order_transfer/study.py) · [Ext-1](results/order-sketchy_1.json) · [Ext-2](results/order-sketchy_2.json). Pilot băm trước, 800 / 672 sketch, 32 mỗi lớp, gallery 17.100 / 12.552 giữ mọi dòng trùng. mAP@all / mAP@200. Seed 42, T4 Kaggle, không mốc, không gradient. Khoảng 95% từ 5.000 lần lấy mẫu theo lớp, không hiệu chỉnh nhiều phép thử.

```powershell
python -m experiments.word_order_transfer.verify
python -m pytest tests/test_word_order_transfer.py -q
```
