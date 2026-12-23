# Hai phép kiểm tra trên kết quả lưu của Sketchy Ext‑1

Ngày 23/12/2026, nhánh `research/paired-prompt-agreement` trên `4922e206`. Đã biết điểm gốc, phân nhóm bất đồng và các cận trong role_orderlimit. Đây là phân tích phát triển. Đăng ký trước khi tính điểm hai quy tắc bên dưới. Không sử dụng Ext‑2 hay TU để ra quyết định.

## Kiểm tra chẩn đoán trước

Theo role_specsingle-plan, với từng sketch lấy đúng cột bỏ từ chỉ nhãn thật khi đã chấm đủ 33 hạng. So cùng tập B1 và W₀, xét thêm giao Z. Tính mức tăng W₀ trừ B1 ở ba trạng thái, giới hạn khi thiếu quan sát theo AP thuộc [0,1]. Không coi phép bỏ theo tên lớp là thuật toán.

## Hai giả thuyết cho từng sketch riêng

1. 601 tên. Khi W₀ và B1 chọn hai tên khác nhau và B1 đặt quá nửa khối lượng vào một tên, B1 có thể tránh lỗi của W₀ do từ cạnh tranh. Chỉ khi ấy dùng thứ hạng B1 thay W₀. So với luôn chọn từng đầu đọc, điều kiện bất đồng riêng, đa số riêng, chọn ngược và kỳ vọng chọn ngẫu nhiên cùng tỷ lệ. Kiểm tra thêm với cùng đầu đọc photo W₀. Yêu cầu đạt +4 so B1 và vượt W₀ với cận dưới CI dương. Đây là phép chọn giữa hai đầu đọc đã có.
2. Z. Nếu tên hạng nhất sau MLP cuối không có mặt trong hai tên đầu ngay trước MLP, thử loại nó trong cả hai phân bố rồi chuẩn hóa. Dự đoán nhãn sai xuất hiện muộn nên loại bỏ sẽ tăng AP. So với không xóa, luôn xóa, hoán vị quyết định, xóa hạng hai, và giữ mẫu số. So cận biết trước AP trên đúng các hàng được chọn với mốc +1,5. Cột bỏ từ chỉ lưu AP chẩn đoán float64 nên dùng để loại, chưa đủ xác nhận thành công. Kiểm tra thêm cận của mọi quyết định giữ hoặc bỏ một trong 33 từ, kể cả thay mẫu số.

Mỗi quy tắc chọn nguyên một thứ hạng đã chấm trên Kaggle. Chỉ sau quyết định mới tra AP. Báo trung bình theo truy vấn, CI95 theo lớp ghép cặp 5.000 mẫu seed 42 với gallery cố định. Báo cận cả khi không thể lựa chọn tốt bằng tín hiệu sẵn có. Không dò ngưỡng. Nếu cả hai thất bại, chuyển sang sửa bằng chứng liên tục trên mọi từ.
