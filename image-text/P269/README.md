# P269 · Tỷ trọng mất AP theo bằng chứng thật sự của từng phía

Đăng ký 27/12 trước chạy. P268 trên Ext-2 có 242 trường hợp trượt tên trong top 32 lẫn đọc riêng patch, mất 17,55 điểm. P261 và P264 cho thấy chọn từ riêng có thể dự báo cả lớp sai. Chưa biết với lỗi đứng trước một photo đúng, sketch có ưu tiên sai chính đối thủ hay chỉ có nhiều từ cạnh tranh ở giữa. Đo nguyên Route, β 90 và CLIP gốc, không thêm phương pháp. Trên từng thứ hạng đã trả, với N ảnh đúng trong phạm vi chấm, gán mỗi ảnh sai đứng trước một ảnh đúng hạng r khối lượng 1/(Nr). Tổng chính xác bằng 1−AP nếu N>0. Đặt riêng các truy vấn N=0. Với cặp lớp y đúng và z sai đều có tên trong 32.875 từ, bộ chấm phân nhóm Q theo q(y)>q(z), P theo p_dung(y)>p_sai(y), B theo p_sai(z)>p_dung(z). Đây là xét cột trên hai ảnh, không lập bộ phân loại đóng. Báo thêm độ phân biệt đồng thời của hai tên trong cả hai photo. Nhóm thiếu tên và hòa xử lý riêng. Bộ chấm giữ dữ liệu tối thiểu sau khi nhận điểm, cấm truyền tên lớp hoặc chỉ số từ về worker. Cùng seed và 40/lớp của P261.

Dự đoán nếu sai chủ yếu do sketch không phân biệt hai khái niệm thì Q sai phải chiếm đa số phần mất có đủ tên trên cả hai split. Nếu Q và P đồng thời đúng vẫn chiếm nhiều, cần kiểm tra sự cạnh tranh giữa các từ khác trong tích vô hướng. Nếu số phần trăm AP mất còn quá nhỏ cho mục tiêu, bỏ hướng này. Đây là phân rã mô tả có điều kiện trên các cặp bị đảo, không tự suy quan hệ nhân quả. Không dùng oracle làm điểm.


## Đánh giá

Kết quả và cách tính ở [P270](../P270/README.md). Thống kê cụm lớp trong fractions.csv và decomposition.csv.
