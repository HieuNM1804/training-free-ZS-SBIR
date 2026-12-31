# P1122 | Đổi query trên sketch có đảo được lỗi sớm?

Chỉ đổi query sketch N49 sang F49, giữ photo F49. Trong nhóm lỗi N49 đã nghiêng về lớp nhầm ở CLS11, tên đúng quay lại 5/69 và 5/72. AP qua từ thay đổi gần 0 và −0,85 điểm.

Hậu kiểm P1052, P1095, P1111, P1121. Nhóm miss chọn theo lỗi đầu ra. Nhóm native lấy lớp sai mạnh nhất của CLIP gốc trên mọi tên ánh xạ được, không chọn theo N49 hoặc F49. Nhãn và ảnh nguồn chỉ dùng hậu kiểm. Cột rescued và broken đếm quyết định tên, lặp ở hai cách chấm. Bootstrap cụm lớp 10.000 lượt seed 42, khoảng đồng thời cho sáu hiệu ứng trong từng nhóm và split. Không suy ra tầng gây lỗi. F49 giữ residual và MLP, khác FP thuần. Chạy audit.py.
