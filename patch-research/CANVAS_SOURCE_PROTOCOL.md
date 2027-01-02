# FP bỏ hướng giấy trắng có sửa độ giống nhau?

[Thử nghiệm cũ](CANVAS_FACTORS_RESULTS.md) dừng vì TTA. Theo [phép chiếu](CANVAS_SPAN_PROTOCOL.md), [D²O](https://proceedings.mlr.press/v306/luo26i.html) và [mã gốc](https://github.com/MAiTL-Group/D2O/blob/d3a517ddace3b76ab31309a6d21eedde39adf608/ADAPT_online_ecw_adapt_probe.py#L272), tách hiệu ứng loại hướng khỏi thay đổi chuẩn. Chỉ dùng ảnh gốc và không gian 50 vector cố định từ giấy trắng, không ước lượng từ dữ liệu.

Tách phép trừ thành trục FP trắng và 49 hướng trực giao còn lại. Yếu tố thứ ba chia cho chuẩn photo sau chiếu. Chuẩn sketch là hằng số dương theo truy vấn. Chấm tám tổ hợp và P376. Tính Shapley ghép lớp. Chỉ ưu tiên loại hướng khi đóng góp tổng hai thành phần tử số dương có CI95 cả hai split.
