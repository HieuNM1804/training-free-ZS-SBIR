# P178 · Phép chuẩn hóa cuối không chi phối tương tác đảo hạng

Khi tách chênh lệch photo trừ sketch của P177, phần lớn tương tác xảy ra khi chuyển từ biên liên tục sang dấu đúng sai. Thành phần do chuẩn hóa vector sau cộng nhỏ hơn tổng hai phần còn lại 3,917 điểm [2,541, 5,852]. H1, H3 đạt và H2 trượt. Loại giả thuyết mẫu số cosine chi phối. Các số sau tính theo số cặp có trọng số cố định trên từng ảnh đúng. Không phải mức tăng mAP.

|Thành phần của K|Điểm|CI95 ghép lớp|
|---|---:|---:|
|Độ dài trước khi cộng A|0,456|[0,201, 0,728]|
|Chuẩn hóa sau khi cộng B|0,714|[0,297, 1,157]|
|Ngưỡng đổi dấu biên H|4,174|[2,785, 6,056]|
|Tổng K|5,345|[3,627, 7,509]|

Sai lệch tuyệt đối B phía sketch trung bình 0,0000375 điểm. Chênh B ở đầu trừ cuối theo hạng NP 1.000 là 0,218 [0,096, 0,349]. A, B, H phụ thuộc đường phân rã. Kết quả chỉ giải thích tương tác của ba đối chứng NP, không xác định lỗi còn lại ở FP. Chuyển sang kiểm tra tín hiệu lớp đúng ở các lỗi sau hạng 1.000.

Ext‑1 phát triển, 14.179 sketch, 17.100 photo gồm bản trùng, hai Tesla T4 offline. CLIP 30,161, FP 69,159, Qunit 66,764 và Punit 65,682 mAP@all. 142 đoạn khớp hai kho đầy đủ, tái lập 11 đối chứng P177 và K theo ID. Đảo gallery cho 34 lượt khác bit, sáu lượt đổi vị trí trong top 512, giữ top 100 và 200. Sai số AP theo dải hạng tối đa 2,22e−16. Chỉ dùng chẩn đoán. Tái kiểm với finish.py và check.py. [Khóa](plan.md) · [Nguồn](sources.md) · [Cặp](paired.json) · [Số liệu](decision.json) · [Kiểm tra](validation.json)
