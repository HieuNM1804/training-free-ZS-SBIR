# Đổi hệ trục chung, giữ hình học trước căn có dấu

Đối chứng âm của [moment](turn-plan.md) trên Ext‑1 phát triển. Giữ nguyên mảng thông điệp sketch M và hướng photo p. Nhân cả hai bên với cùng ma trận trực chuẩn R. Mọi tích vô hướng trước căn, kể cả giữa từng ô và photo, cùng phổ MᵀM được bảo toàn. So ba hệ trục như [đối chứng cực tính](polarity-plan.md), gồm gốc, Hadamard chuẩn hóa và QR Gaussian seed 42. Không chọn trục theo điểm, không gộp, không thay đổi ảnh, không dùng chúng làm MVP.

Tính AP và P@100 cho g và A trong [phép so trước](reloss.md). Kiểm tra trên cùng gallery nguyên bản bằng evaluator cũ và độ lệch số học trước căn. Thêm bình phương cosine gốc b để tách tác dụng của phép bình phương. Tách riêng (g−b), (A−g), (A−b) trong từng hệ trục. Tính tương tác bằng chênh lệch từng hiệu giữa gốc và hai đối chứng. Tính cả tỷ lệ đảo dấu lợi ích theo sketch. Bootstrap ghép 5.000 lần theo 25 lớp seed 42.

Chỉ gán lợi ích riêng của moment cho trục gốc nếu tương tác của A−g có cận dưới dương cho cả hai đối chứng. Chỉ nói hiệu còn tồn tại sau đổi cơ sở nếu hiệu đó dương với cận dưới dương ở cả hai. Nếu gốc có lợi thế ở cả g và A mà tương tác không rõ, chỉ quy dấu hiệu chung cho căn có dấu. So với hai phép đổi trục cụ thể chưa chứng minh tính bất biến theo mọi phép trực giao. Không thay đổi thuật toán hay mở thêm nhánh sau phép đo này.
