# P209 · Đối chứng cho ảnh hưởng của độ dàn đều

P205 và P206 giữ thứ tự từ để tách ảnh hưởng của giá trị logit. P207 cho thấy một phép dịch phía truy vấn có thể làm thay đổi xếp hạng ngay cả khi ứng viên không thay đổi. P209 xét thành phần theo một hướng xác định trước trong không gian token.

Viết x = a e + s u, y = b e + t v. Các vector x, y là căn xác suất đơn vị, e là hướng đều đơn vị, u và v trực giao với e và có chuẩn một. Trên mọi hoán vị tọa độ của y lấy đều, kỳ vọng tích vô hướng là ab. Phương sai bằng s²t²/(V−1) do các tọa độ có cùng phương sai và tổng cố định. Vì vậy x·y trừ kỳ vọng bằng st u·v. Với một sketch, chia cho s không đổi thứ hạng. Chia thêm cho t làm thay đổi ưu tiên photo. Khi s và t dương, chuẩn hóa theo độ lệch chuẩn cho tương quan Pearson nhân căn V−1. Thử mọi hoán vị trên ví dụ tổng hợp V từ 2 đến 8 bằng permutation_affinity.py.

Đây là phép kiểm tra hình học. Token có liên hệ ngữ nghĩa nên hoán vị đều không phải mô hình sinh dữ liệu. Phép trừ trung bình và Pearson là kỹ thuật đã biết. Không dùng làm tuyên bố tính mới. P206 dùng phép trực giao trên tọa độ CLIP để tạo dãy logit thay thế. Phép đó khác với hoán vị các vị trí token trong công thức kỳ vọng.
