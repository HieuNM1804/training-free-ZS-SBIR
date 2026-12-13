# Cùng sketch và photo đúng lớp, đổi ảnh gây nhầm hay cách chấm?

Có 2.231 sketch thuộc bốn lớp chung của hai split Sketchy. Toàn bộ 2.205 dòng photo thuộc các lớp này có cùng đường dẫn và thứ tự ở cả hai split. Giữ nguyên biểu diễn từng truy vấn và tất cả ứng viên của mỗi gallery. Điểm cặp ảnh chung lệch tối đa 5,96 × 10⁻⁸. Chấm lại mỗi gallery theo cả AP@all và AP@200 để tách ảnh hưởng của thành phần gallery khỏi ảnh hưởng của ngưỡng AP. Các phép chấm bổ sung chỉ dùng chẩn đoán. Kết quả benchmark chính vẫn dùng đủ mọi truy vấn và đúng ngưỡng từng split.

| Phương pháp | Ext-1 AP@all | Ext-1 AP@200 | Ext-2 AP@all | Ext-2 AP@200 |
|---|---:|---:|---:|---:|
| B1 k = 601, β = 30 | 62,470 | 72,888 | 63,767 | 72,945 |
| Đồng thuận từ gốc nhân B1 | 65,497 | 70,395 | 68,079 | 69,978 |
| Phản chiếu, gộp patch trước | 73,450 | 81,584 | 74,081 | 80,964 |
| Phản chiếu, đối chiếu B1 trước | 73,488 | 81,389 | 74,305 | 80,882 |

Thêm đồng thuận từ gốc vào B1 tăng AP@all **3,027 / 4,312**, đồng thời giảm AP@200 **2,493 / 2,967**. Sự đổi dấu lặp lại trong cả hai gallery. Đổi ngưỡng trong cùng gallery làm 482 / 470 truy vấn đổi dấu mức tăng. Khi giữ AP@all và đổi gallery, 181 truy vấn đổi dấu. Với AP@200, con số này là 279. Chỉ tính hai dấu ngược hẳn nhau, không tính chênh lệch bằng 0. Với phương pháp cục bộ, mức tăng so với B1 giữ dấu dương ở cả bốn phép đo.

Để kiểm tra nguyên nhân, lấy từng cặp gồm một photo đúng và một photo sai, tính tỷ lệ ảnh sai xếp cao hơn, cho nửa điểm khi hòa. Tính trung bình đều qua các lớp sai cho từng truy vấn. Khi thêm đồng thuận từ, tỷ lệ đảo cặp này giảm 1,864 / 2,186 điểm phần trăm. Tuy vậy P@100 giảm 2,158 / 3,080. Ngay cả khi thay mẫu số AP@200 trong phép chẩn đoán bằng min(200, số photo đúng lớp), thay vì số photo đúng trong top 200, mức tăng vẫn âm ở cả hai gallery, lần lượt −0,276 / −0,799. Trọng số ở đầu thứ hạng thay đổi cách đánh giá phương pháp.

## Lớp nào bị ảnh hưởng?

| Truy vấn chung | Số sketch | B1 AP@all Ext-1 / Ext-2 | Thêm đồng thuận từ | Phương pháp cục bộ |
|---|---:|---:|---:|---:|
| scissors | 558 | 83,21 / 76,61 | 85,63 / 84,07 | 88,18 / 86,22 |
| tree | 533 | 54,38 / 67,46 | 66,19 / 77,72 | 74,58 / 84,23 |
| wheelchair | 542 | 88,12 / 89,55 | 92,05 / 93,64 | 90,43 / 91,91 |
| windmill | 598 | 27,08 / 25,12 | 22,03 / 21,39 | 43,45 / 38,38 |

Với tree, 60,57% lỗi top 200 của B1 ở Ext-1 đến từ pineapple. Trên Ext-2, pear đóng góp 45,89% số lỗi. Các lớp gây nhầm cụ thể thay đổi theo thành phần gallery. Chỉ dùng các tên này sau khi đã tính xong thứ hạng. Bốn lớp có sẵn trong cả hai split chưa đại diện cho toàn bộ phân bố tác vụ. Lần chấm lại trên phần chung lệch trung bình dưới 0,000041 điểm mAP và 0,00045 điểm precision so với lấy đúng các dòng này trong lần chấm đầy đủ.

[Kiểm tra và tính thứ hạng](../../../experiments/shared_query_distractors/study.py) · [Bảng đầy đủ](results/paired.json) · [Từng truy vấn và số lỗi mỗi lớp](results/paired.npz) · [Đối chiếu B1 và phương pháp](../local-lexical-agreement/README.md)

```powershell
python -m experiments.shared_query_distractors.verify
```
