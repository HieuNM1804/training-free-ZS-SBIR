# Tín hiệu xóa nét có còn khi giữ nguyên góc với sketch gốc?

[Độ lệch chuẩn log xác suất](INK_CONTRAST_RESULTS.md) cho mức tăng nhỏ trên nhiều lớp. [Độ nhạy qua phép chiếu cố định](WORD_SENSITIVITY_RESULTS.md) trước đó chưa tách được hình học phụ thuộc query. Giả thuyết ở đây là hướng thay đổi của vector sau khi xóa, so với từ vựng và bên ngoài trục sketch, mang thông tin vượt độ lớn thay đổi chung và các đặc điểm của từ.

## Đối chứng

Viết Q đơn vị và Xᵢ là vector khi xóa một ô. Dùng phản xạ Householder H đưa Q về e₁. Lấy một ma trận trực giao O kích thước 511 bằng QR của Gaussian với quy ước đường chéo R dương, cố định trước khi xem sketch. Dùng chung trong một lần chấm. Thay Xᵢ bằng Xᵢ H diag(1,O) H, giữ Q. Độ dài, tích giữa mọi cặp Xᵢ và tích Xᵢ·Q bất biến. Thay đổi logit so với các hướng từ. Chấm đủ quy tắc độ lệch chuẩn như trước. Dùng ba seed 42,43,44 định trước, báo trung bình chỉ số từng seed (không trộn điểm). Đo cả phép đảo dấu O=−I, giữ trục Q và các hướng biến đổi tới dấu.

Tách đóng góp do hình học bằng hai đối chứng khác. Gọi M=Σq(w)T_w là trung bình từ ở sketch gốc. Thay log xác suất bằng xấp xỉ bậc một, s(w) tỷ lệ độ lệch chuẩn của Xᵢ·(T_w−M). Nếu hướng vuông góc đẳng hướng, kỳ vọng phương sai sau xoay là Var(Xᵢ·Q) h² + V⊥ (||T_w−M||²−h²)/511, h=Q·(T_w−M), V⊥ là tổng phương sai phần vuông góc. Lấy căn làm đối chứng, không nhận nó là kỳ vọng độ lệch chuẩn. Thêm chuẩn ||T_w−M||, chuẩn trừ trung bình từ vựng cố định, căn phương sai [qua phép chiếu](patchstudy/word_sensitivity.py). Không học hay dò hệ số.

Dự đoán phép xóa thật hơn xoay ở cả hai split với CI 95% ghép lớp loại 0, và dạng tuyến tính còn hơn cận tham chiếu đẳng hướng. Nếu không, không tiếp tục cách giải thích đòi hỏi hướng chi tiết. Cần so với P376, FP, hai bản và các thước đo gốc ở chi phí thấp. Báo tỷ lệ thay đổi từ dẫn đầu, mAP, P@K, trắng top 200, hạng đầu, nhóm FP và P376 đối nghịch. A100, evaluator KD-SBIR, ảnh trùng giữ nguyên, seed phá hòa và 10.000 bootstrap là 42. Dựng lại chỉ mục khi kiểm tra độc lập. Không dùng TU-Berlin. Các phép xoay là đối chứng trong không gian đặc trưng, không phải ảnh thực.
