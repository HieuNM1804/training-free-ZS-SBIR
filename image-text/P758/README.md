# P758–759 · Khi mô tả của một từ khác làm đổi thứ hạng

[Thiết kế](plan.md) · [Các câu](bank.json) · [Chọn câu](pilot.csv) · [Từng lớp](decomposition.csv) · [Đối thủ](rivals.csv) · [Cả bảng](joint.csv) · [Cách chấm P756](../P756/README.md)

Hai vòng dùng chung mẫu chọn 1.000 / 840 và mẫu kiểm tra 1.558 / 1.283 sketch tách theo ảnh nguồn, giữ đủ gallery. Cả hai mẫu đã được phân tích. Có dùng nhãn phát triển để chọn lớp và câu. Không dùng làm kết quả chính thức. Các câu chỉ thay phía sketch làm giảm AP lớp trong 30/32 phép thử ở mẫu chọn, gồm 16/16 ở P756 và 14/16 ở P758. Không suy rộng tỷ lệ này cho 601 tên.

| Câu thay riêng phía photo | AP mặc định | AP mới | Chênh lệch và khoảng 95% |
|---|---:|---:|---:|
| a photo of the concert harp. | 82,74 | 86,73 | +3,99 [3,64, 4,34] |
| a photo of the house window. | 79,76 | 80,05 | +0,29 [0,04, 0,55] |
| a photo of the parrot on a perch. | 90,08 | 90,45 | +0,36 [−0,43, 1,45] |
| a photo of the bottlenose dolphin. | 88,67 | 88,48 | −0,19 [−0,49, 0,06] |

Khoảng theo từng lớp chưa hiệu chỉnh nhiều kiểm định. Khi thay cùng lúc theo lựa chọn P758, Ext‑1 tăng 0,104 [−0,147, 0,513] và Ext‑2 giảm 0,090 [−0,354, 0,233] điểm. Cụm chung cũng đạt +0,132 / +0,080. Chưa đủ bằng chứng về lợi ích tổng thể.

## Đối chứng cạnh tranh trên Ext‑2

Giữ câu mặc định của window và kéo dài 600 câu khác làm AP từ 79,76 xuống 67,71. Trả riêng door về câu gốc giúp +4,96, closet +3,17, waffle −0,001. Trả cả ba về câu gốc ở hai phía giúp +8,78 [3,80, 14,46], bù 72,8% phần giảm do 600 từ, còn thấp hơn mặc định 3,28 điểm. Top 1 đúng ở sketch từ 23/66 thành 31/66. Với skyscraper, trả tower, rocket và office building về câu ngắn lại giảm từ 64,20 xuống 62,17. Không thể suy ra tác động lên AP chỉ từ tần suất đối thủ đứng đầu. Ba đối thủ chọn từ kết quả P757 trên cùng mẫu. Phép thử không định vị được từng encoder.

Chạy `build.py`, `transfer.py abd630 p758 launch`, `sequence.py` trong điều kiện P756 rồi `rivals.py`. Có thể chạy lại `rivals.py` từ các bảng đã lưu mà không cần GPU.
