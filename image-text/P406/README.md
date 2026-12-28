# P406 · Trần chọn một trong bốn đầu ra đã đo

Phân tích hậu kiểm có nhãn. Với từng sketch i và các AP a(i,j) đo trên cùng photo, bất kỳ bộ chọn j(i) nào cũng thỏa a(i,j(i)) ≤ max_j a(i,j). Lấy trung bình trên tất cả sketch cho trần chính xác của lớp bộ chọn hữu hạn đó trên tập đã đo. Kết quả không áp dụng cho việc tạo biểu diễn mới bên trong encoder.

|Các đầu ra được phép chọn theo nhãn|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Chỉ đổi query khi đọc 49 patch|77,775958|77,192076|
|Chỉ đổi đọc CLS ở query cố định|77,381890|77,194345|
|Chỉ đổi đọc CLS ở query tự nhiên|77,730330|77,799998|
|Cả bốn cách đọc P376|79,259327|80,354840|

Ngay cả chọn theo nhãn cũng thiếu 0,740673 điểm trên Ext-1. Bác bỏ hướng xây bộ chọn giữa bốn đầu ra này. Không dùng oracle làm kết quả thuật toán. Đầu ra tốt nhất duy nhất theo thứ tự DD, native, natural49, fixed50 có 6092, 1879, 3742, 2466 trường hợp trên Ext-1 và 1992, 2813, 1782, 2150 trên Ext-2. Có 3957 trường hợp hòa ở Ext-2. Tái lập bằng report.py sau P376. Xem ceiling.csv cho CI 95% ghép theo lớp 10.000 lần, seed 42.
