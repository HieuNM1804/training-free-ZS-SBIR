# Vùng nào của sketch góp vào chênh lệch ở cùng cosine?

Phân tích tiếp theo [kiểm tra đã khóa](support-protocol.md) sau khi thấy số patch hiệu dụng phía sketch nhỏ hơn khi khớp đúng. Chỉ dùng nhóm primary ở phía sketch đã cố định. Đây là phép truy nguyên ở cấp patch, không có thuật toán mới. Giữ nguyên mọi cặp của chẩn đoán trước, kiểm tra số cặp và đối chiếu tổng phần âm từng truy vấn. Dùng hai GPU cho hai tập batch rời nhau. Không đổi ảnh, attention, embedding hay thứ hạng.

Với mỗi sketch, tính chênh lệch giữa photo đúng và nội suy hai photo sai rồi lấy trung bình theo tất cả photo đúng có đối chứng. Lưu bản đồ 49 vị trí cho ba đại lượng

$$
d_i = \Delta c_i,\qquad n_i = \Delta [-c_i]_+,\qquad e_i = \Delta(c_i^2).
$$

Tổng $d_i$ phải bằng 0 đến sai số dấu phẩy động, vì hai phía đã khớp cosine. Phần dương chênh lệch chính xác bằng $d_i+n_i$. Tổng $n_i$ là tín hiệu đối nghịch tăng thêm khi ghép đúng. Tổng $e_i$ đo thay đổi năng lượng của toàn bộ thông điệp có dấu, không đồng nhất với số vị trí hiệu dụng chỉ dùng phần dương.

Chia ô theo chuẩn chẩn đoán trước. Ô có tổng sai phân pixel dương được gọi là ô có nét. Ô phẳng có tổng sai phân đúng bằng 0. Đây là dấu vết nét tại đầu vào, không phải nhãn đối tượng. Với mỗi bản đồ, tính phần trên ô có nét và ô phẳng. Sau khi tính hết cặp ảnh, so tổng chênh lệch trên ô có nét đã trừ phần kỳ vọng theo diện tích của chính mask với hai đối chứng

1. Trung bình các mask của những bản vẽ khác cùng nguồn, bỏ chính nó khi lấy trung bình. Chỉ dùng nguồn có ít nhất hai bản vẽ khi so ghép cặp.
2. Trung bình các mask khác nguồn nhưng cùng lớp. Loại toàn bộ bản vẽ chung nguồn khỏi đối chứng này.

Mỗi đối chứng đều đã trừ diện tích tương ứng trước khi so. Những mask đối chứng chỉ tham gia tính thống kê sau chấm. Chúng không tham gia biểu diễn hay truy hồi. Đo riêng phần gắn với bố cục chung và phần còn lại gắn với vị trí nét riêng của bản vẽ. Không kết luận nhân quả về nền ảnh photo từ phép đo này.

Kiểm định chính là tổng d, n, e có trọng số bằng mask đã trừ diện tích của bản vẽ trừ đi mask đã trừ diện tích của những bản khác cùng nguồn. Dùng các nguồn có đối chứng, mỗi nguồn một trọng số trong lớp. Mỗi lớp có trọng số như nhau. Báo khoảng đồng thời Bonferroni cho ba kiểm định với 50.000 lần bootstrap 25 lớp, seed 42. Nếu khoảng chứa 0, không coi vị trí nét riêng là lời giải thích đã được ủng hộ cho đại lượng tương ứng. Báo cả trung bình theo bản vẽ như kiểm tra độ nhạy.
