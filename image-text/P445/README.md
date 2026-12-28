# P445 · Khi giảm một từ không đủ sửa lỗi

Hậu kiểm trên nhóm P442, dùng các xác suất DD đóng băng và dot tính lại bằng float64. Một lỗi còn tồn tại khi có ít nhất một photo sai vượt mọi photo đúng. Không dùng nhãn hoặc gallery để đề xuất sửa một sketch khi suy luận. Cận được tính với mọi cách giảm tối đa s tọa độ, kể cả chọn từ bằng đáp án. Không cho phép tăng tọa độ khác. Đọc [chứng minh](plan.md) và [kết quả](bounds.csv).

|Cận dưới số tọa độ phải giảm|Ext-1, 2.187 truy vấn|Ext-2, 2.662 truy vấn|
|---|---:|---:|
|Ít nhất 2|1.556 (71,15%)|1.742 (65,44%)|
|Ít nhất 3|1.144 (52,31%)|1.145 (43,01%)|
|Ít nhất 5|793 (36,26%)|725 (27,24%)|
|Ít nhất 9|481 (21,99%)|393 (14,76%)|

CI 95% ghép lớp 10.000 lượt seed 42 của hàng đầu là [63,47%, 78,29%] / [59,89%, 71,13%]. Dùng một photo sai đầu tiên chỉ chứng minh 57,66% / 51,09%. Phép thử trên 9.520 trường hợp nhỏ không vi phạm cận. Không có ca được chứng minh bất khả thi bằng một thay đổi mà P444 đã sửa được. Sai số tích lũy được hạn chế bằng tính double và chỉ ghi nhận biên trên 1e-12. Đây là kiểm tra thứ tự của dot thực, không bảo đảm thứ tự ở các trường hợp hòa theo KD. Không suy ra cận mAP hoặc cận cho tăng tín hiệu khác. Không diễn giải giảm trọng số một từ là sửa một hướng bên trong encoder.

Tái lập bằng launch.py, fetch.py, report.py với P376, P442, P444. [Khóa cấu hình](locked.json).
