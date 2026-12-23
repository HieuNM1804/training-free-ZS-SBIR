# Khi nào tăng số từ có ích cho truy hồi?

22/12/2026 · Ext‑1 phát triển · 14.179 sketch và 17.100 photo · [Đăng ký](role_sharedcomp-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_bsharedcomp.py) · [Z](../../../experiments/ext1_pair_replay/role_nsharedcomp.py) · [CPU](../../../experiments/ext1_pair_replay/role_sharedcomp_report.py) · [Số liệu](role_sharedcomp.txt)

Hai lượt dùng hai từ điển riêng. Mỗi lượt đánh dấu 355 từ trùng ID ở cả hai. A là điểm khi chỉ còn phần chung. H thêm từ riêng vào mẫu số softmax. R thêm chúng vào tử số của tổng tích với mẫu số phần chung. F là điểm đầy đủ. P giữ xác suất từng ảnh và hoán vị ID phần riêng ở một phía. U là điểm kỳ vọng theo phép hoán vị. Các đối chứng chỉ dùng để chẩn đoán.

| Từ điển | A | H | R | F | P | U |
|---|---:|---:|---:|---:|---:|---:|
| W₀ |74,056|72,494|71,094|74,587|70,003|72,852|
| Z |74,056|65,026|53,569|75,101|59,033|68,730|

Mức chênh Z trừ W₀ theo đường A → H → F là −7,47 [−11,57, −3,67] rồi +7,98 [1,26, 15,95]. Theo đường A → R → F là −17,52 [−27,97, −6,00] rồi +18,04 [10,71, 25,36]. Hai thứ tự đảo dấu vai trò của từng tổng. Chênh lệch tương tác là +25,51 [19,99, 30,94]. Không thể quy lợi ích cho riêng chuẩn hóa. Hiệu ứng ròng chỉ +0,51 [−4,27, 6,29].

Trên 17 lớp có tên chính xác trong C, Z kém W₀ 5,18 điểm [−7,66, −2,81]. Trên 8 lớp khác, Z hơn 12,81 [0,09, 27,09] với 4/8 lớp tăng. Ví dụ windmill tăng từ 23,45 lên 63,27 nhưng tree giảm từ 73,43 xuống 55,40. Đây là phân tầng sau chấm. Cấm dùng nhãn để chọn từ điển khi truy hồi.

Trong 1.587 ảnh nguồn có ít nhất một sketch chọn từ đứng đầu trong C và một sketch chọn ngoài C ở Z, lấy hiệu trung bình AP nhóm ngoài trừ nhóm trong trên mỗi nguồn, cân đều theo nguồn. F−A thấp hơn 4,97 [−7,30, −2,78] ở nhóm ngoài. Chênh H−A là −4,10 [−5,98, −2,14]. Chênh F−H là −0,87 [−3,19, 1,77]. Dù vậy nhóm ngoài chịu thiệt thêm 2,96 [0,63, 5,50] khi hoán vị từ riêng. Không thể suy ra rằng nên bỏ từ riêng hay tự chuyển từ điển theo từ thắng.

Sắp trực tiếp FP64 trên xác suất FP32. Sai khác AP trung bình tuyệt đối so với evaluator gốc dưới 0,0008 điểm ở cả ba baseline, lớn nhất ở một truy vấn Z là 0,0524 điểm. Hai lượt A lệch tuyệt đối trung bình 0,0000101 điểm. Khoảng 95% bootstrap lớp ghép seed 42 với gallery cố định. Mỗi lần hoán vị dùng một ánh xạ duy nhất, khoảng không bao gồm độ bất định giữa hoán vị. Dữ liệu [W₀ và B1](role_bsharedcomp.npz) và [Z](role_nsharedcomp.npz).

Kiểm tra độ bền sau khi xem kết quả, giữ cách lấy hiệu ngoài trừ trong. Với Z, mức F−A dao động từ −5,27 tới −4,17 sau khi lần lượt bỏ một lớp khỏi thống kê. Đếm đều từng cặp sketch được −5,35 [−7,36, −3,41] trên 11.440 cặp. Trên 141 nguồn có số sketch hai phía bằng nhau còn −5,81 [−8,62, −3,15]. Nếu cấp trọng lượng bằng nhau cho từng lớp, ước lượng là −2,63. Điều kiện chọn nguồn giới hạn suy luận cho 1.587 nguồn có hai kiểu sketch. Chênh giữa hai nhóm có thể phản ánh độ khó nét vẽ.
