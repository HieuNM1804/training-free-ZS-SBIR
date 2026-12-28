# P442 · Bản vẽ cùng nguồn có bị cùng ảnh sai vượt?

Xét một lỗi nghiêm ngặt. Trong 200 ảnh đầu DD có ít nhất một ảnh sai được cả bốn đầu đọc P376 cho điểm cao hơn mọi ảnh đúng, loại hòa khỏi điều kiện. Kết quả trên cả 14.179 / 12.694 sketch, giữ trùng. Điểm bốn đầu đọc tái lập đúng từng AP. Nhãn và ảnh nguồn chỉ dùng hậu kiểm.

|Quan sát|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Truy vấn mắc lỗi|2.187|2.662|
|AP của nhóm|22,758|22,562|
|Phần mất so với 100 do nhóm đóng góp|11,914 điểm|16,239 điểm|
|Tỷ trọng trong tổng phần mất|50,17%|63,75%|
|Số sketch neo có đủ cặp đối chứng|1.574|2.141|
|Trùng lớp sai, cùng nguồn so với khác nguồn|24,871% so với 18,763%|33,634% so với 27,756%|
|Chênh điểm phần trăm, CI 95%|+6,108 [3,842, 8,671]|+5,878 [4,300, 8,349]|
|Chênh trùng ID photo, điểm phần trăm|+0,704 [0,265, 1,304]|+1,484 [0,882, 2,197]|

Sau khi ghép cùng lớp thật và số photo sai theo khoảng lũy thừa hai, chọn đều một photo sai từ mỗi sketch theo kỳ vọng. CI bootstrap ghép theo lớp 10.000 lần, seed 42. Tính cả các nhóm rỗng ở đối chứng riêng, xác suất trùng ít nhất một ID tăng 1,180 / 1,777 điểm phần trăm. Liên hệ với ảnh nguồn có thể phản ánh nội dung, góc nhìn hay tín hiệu lặp khác. Không đủ để quy kết cho hình dáng. Mức AP mất trong nhóm không phải mức tăng có thể thu hồi. Chưa có đóng góp phương pháp.

Chạy launch.py, fetch.py, report.py và any_overlap.py sau P291, P376 và P439. Xem [kế hoạch](plan.md), [kiểm tra](checks.json), [ghép cặp](overlap.csv) và [giao không rỗng](any_overlap.csv).
