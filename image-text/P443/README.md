# P443 · Liên hệ với nguồn ảnh sau khi giữ cố định từ đầu

Phép ghép P442 với cùng sketch neo, cùng lớp thật, thay sketch cùng nguồn bằng sketch khác nguồn có cùng từ đứng đầu DD và cùng khoảng số photo sai. Không buộc sketch neo có cùng từ đầu với hai sketch đem so. Hậu kiểm có nhãn. CI 95% bootstrap ghép lớp 10.000 lần seed 42.

|Đại lượng|Ext-1|Ext-2|
|---|---:|---:|
|Số neo đủ điều kiện so với P442|713/1.574|1.194/2.141|
|Số lớp có neo|21/25|21/21|
|Chênh xác suất trùng lớp sai trên chính tập neo này khi chỉ giữ độ nặng|+9,427|+9,047|
|Giữ cả từ đầu, điểm phần trăm|+2,591 [0,202, 5,634]|+0,727 [0,094, 1,509]|
|Chênh xác suất trùng ID photo sai, điểm phần trăm|+0,790 [−0,235, 2,216]|+0,402 [−0,112, 0,699]|

Từ đầu có liên hệ mạnh với sự trùng lớp sai. Trên phần ghép được vẫn còn liên hệ với ảnh nguồn ở cấp lớp. Ở cấp ID cả hai CI chứa 0. Không quy kết nguyên nhân do đặc trưng hình dáng hay do riêng từ đầu. Chọn theo từ đầu loại nhiều neo, vì vậy không so trực tiếp với trung bình trên toàn bộ neo P442. Tái lập bằng report.py sau P442 và P301. Xem [kế hoạch](plan.md) và [số liệu](overlap.csv).
