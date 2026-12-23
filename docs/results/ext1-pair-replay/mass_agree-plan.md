# Đối chứng bỏ hai nguồn trên mọi cặp

17/12/2026, `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4, chỉ Ext‑1. Kiểm tra nối tiếp [phân tích chọn theo chuyển đổi](mass_winner.md). Không thay đặc trưng, gallery hoặc cách chấm. Mọi cặp nguồn có trọng số đều. Không chọn theo đổi hạng.

Xét cặp A,B. Với mỗi nguồn k khác A,B trong lớp, r_k là trung bình phiếu +1 nếu A xếp trước B, −1 nếu ngược lại. Với 24 lớp khác, mỗi r_k là trung bình trên bản vẽ trong lớp k. Gọi a,b là trung bình hai nguồn đích, cũng quy về phiếu cho A. Lưu riêng hai nhóm. Tính xác suất đồng ý của hai người ngoài thuộc hai nguồn khác nhau bằng (1+U)/2, U=((Σr_k)²−Σr_k²)/(n(n−1)). Đây là trung bình trên tất cả cách lấy hai đối chứng tách biệt. Đo thêm xác suất một người ngoài đồng ý với một trong hai nguồn (1+(a+b)mean(r)/2)/2. Đối chiếu xác suất cùng chọn của hai nguồn (1+ab)/2. Mọi giá trị tính cho B và C của phân rã hạng một. Kiểm tra độc lập bằng đếm trực tiếp cặp ngoài cho vài ví dụ.

Đòi hỏi tăng xác suất đồng ý trên cả hai phép đo trong lớp và tăng nhiều hơn đối chứng 24 lớp khác, cận dưới 95% dương cho cả bốn chênh. Nếu trượt, không khái quát từ nhóm từng đổi quyết định. Bootstrap ghép theo 25 lớp đích, 5.000 lần seed 42, cố định nhóm ngoài lớp. Chỉ chẩn đoán sau xếp hạng, không coi đây là phương pháp mới.
