# P829–836 · Từ được dự báo và từ có ích cho truy hồi

[Thiết kế](plan.md) · [Đổi hạng tên](results829.csv) · [Cặp đồng nhất](paired830.csv) · [Độ sâu](depth831.csv) · [MVP](results832.csv) · [Hậu kiểm](utility834.csv) · [Khớp số từ](counts835.csv)

## P829–831

P828 tái kiểm tra trần P406. Trên 3.253 / 3.910 sketch có tên ngoài top 32 ở cả bốn cách đọc, chọn giữa DD và natural49 theo hạng tên đúng thay vì luôn dùng P376 chỉ thêm 0,200 / 0,289 mAP toàn tập. Đó là lựa chọn dùng nhãn. Trên cùng nhóm, đổi từ @all sang @200 làm giảm tỷ lệ dư địa lấy lại so với chọn đều 11,19 / 13,55 điểm phần trăm. Thành phần đổi hướng do cắt bảng và đồng điểm lớn hơn do thay mẫu số ở cả hai split. Đây là phân rã theo đường đã ghi trong kế hoạch.

## P832–833

Dùng 83 lớp tham chiếu riêng trong chế độ D. Bổ sung ngữ cảnh từ các tọa độ khác vào moment có điều kiện của P823. Một sketch độc lập khi chấm. Cùng mẫu P630, cả hai gallery đầy đủ. Bootstrap ghép lớp 10.000 lần seed 42.

| mAP | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD |76,423|74,508|
| P376 |76,238|74,810|
| P832 |76,147|74,724|

Loại. P832 tăng 0,128 từ được xác nhận trên 32 ứng viên ở lớp tham chiếu tách biệt nhưng chênh mAP so P376 là −0,092 và −0,085. Không có lợi thế rõ so với tráo từ hay ghép sai nguồn cùng lớp.

## P834–836

Chỉ hậu kiểm 920 cặp P767, cả hai chiều. Nếu biết cả từ nào được bản kia xác nhận và trọng số, 32 ứng viên P832 cho +0,306 / +0,356 điểm, còn các hạng 33–64 cho +0,801 / +1,052. Khớp số từ trên từng sketch cho chênh −0,088 [−0,278, 0,088] / −0,292 [−0,754, 0,078]. Không kết luận cơ chế chọn từ tệ hơn khi giữ số lượng cố định. Tách khỏi benchmark.

Loại hai cột AP khớp trọng số cũ vì có chênh lệch âm ở 109 / 89 truy vấn. P836b cần xác minh lại. Chạy report829.py đến report832.py, report834.py và report835.py trong thư mục này.

## P837–838 · Thêm đúng từ có ích ở đâu?

[Theo nhóm](groups837.csv) · [Chênh lệch có điều kiện](contrast838.csv) · [Thiết kế](plan.md)

P837 dùng cùng truy vấn P834 và phân nhóm P826. Nhóm tên chỉ xuất hiện trong top 32 của bản cho gồm 124/1000 và 116/840 sketch. Giữ nguyên mẫu số toàn tập thăm dò, chênh giữa chuyển đầy đủ và chuyển phần được 32 ứng viên dự báo đúng trong nhóm này là 4,694 / 4,584 điểm. Đây là can thiệp có bản vẽ thứ hai và nhóm do đáp án xác định. Không là điểm có thể công bố của một phương pháp một sketch.

So nhóm trên với phần còn lại, lợi ích bỏ lỡ trung bình cao hơn 37,795 [29,647, 46,748] / 32,373 [21,653, 42,575] điểm AP. Chênh lệch về số từ xác nhận tăng thêm khi có ngữ cảnh là −0,189 [−0,416, 0,052] / −0,203 [−0,442, 0,084]. Các khoảng thứ hai chứa 0. Cần kiểm tra cơ chế giúp khôi phục từ có giá trị dự báo photo cao, tách khỏi số lượng từ trùng. Không dùng nhãn xây đặc trưng. P836b chưa có dữ liệu cục bộ khi lập báo cáo, không suy diễn kết quả từ hai cột bị loại.
## P836b · So bằng cả số từ và lượng xác suất thêm

Đã chạy lại trên Kaggle T4 sau khi xác nhận hash của cả hai gallery và tập tham chiếu P630. Các cột không sửa khớp hoàn toàn với P836. Mỗi cặp từ đã ghép nhận cùng lượng tăng bằng trung bình phần tăng dương, không còn lượng âm. Đọc hai dòng mass của [bảng](counts835.csv). Trên 1.000 / 840 sketch, cách ngữ cảnh trừ cách lấy hạng 33–64 là −0,091 [−0,258, 0,059] / −0,449 [−1,085, 0,085]. Tỷ lệ có cặp để chuyển là 81,60% / 82,14%. Không giữ cách dự đoán theo ngữ cảnh. Hậu kiểm có bản vẽ thứ hai, không phải gain của hệ một sketch. [Cache](cache836b.json) · [Mã](p836b.py)
