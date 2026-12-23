# Quan hệ giữa patch chưa sửa lỗi Semantic ổn định

Chẩn đoán dùng đủ 14.179 / 12.694 sketch và gallery 17.100 / 12.552 ảnh của hai split Sketchy. Mỗi query được ghép hồi cứu với ảnh đúng có điểm Semantic cao nhất và ảnh sai có điểm cao nhất. Nhãn dùng để chọn cặp chẩn đoán. Tất cả phép đo dưới đây là tỷ lệ chọn đúng trong cặp, không phải mAP.

| Phép đọc | Ext-1 mọi cặp (%) | Ext-2 mọi cặp (%) | Ext-1 cặp Semantic sai (%) | Ext-2 cặp Semantic sai (%) |
|---|---:|---:|---:|---:|
| Semantic | 70,19 | 64,84 | 0,00 | 0,00 |
| Cosine thị giác | 56,70 | 55,12 | 40,62 | 46,09 |
| Ghép quan hệ patch | 52,21 | 59,66 | 50,98 | 47,34 |
| Tráo quan hệ photo | 48,16 | 50,44 | 50,13 | 53,89 |
| Phân bố khoảng cách giữa patch | 53,11 | 55,69 | 49,66 | 45,01 |

Có 4.227 / 4.463 query thuộc nhóm Semantic sai. Khi đó Semantic luôn chọn ảnh sai theo cách xây cặp. Kết quả điều kiện cần được đọc cùng kết quả mọi cặp. Cặp đúng có thể chứa ảnh nguồn của sketch, nên các con số chưa tách biệt nhận dạng cùng vật thể và cùng loại vật thể.

Ghép cấu trúc vượt đối chứng tráo trên mọi cặp, nhưng lợi thế chưa ổn định trên các lỗi cần sửa. Trên Ext-1, chỉ dùng phân bố khoảng cách còn cao hơn ghép cấu trúc. Cấu hình này chưa cung cấp cơ sở để phát triển một phương pháp sửa lỗi Semantic. Kết luận giới hạn ở biểu diễn patch trước block cuối, coupling cân bằng và mức regularization đã thử.

Lượt đầu có marginal residual khoảng 0,002 và đã được dừng. Bản sửa cân bằng coupling trước khi đọc điểm cho residual tối đa 5,59e-9 trên hai split. Phép kiểm tra đổi thứ tự patch cho sai lệch 2,38e-7. Các kiểm tra này xác nhận tính khả thi số học và bất biến chỉ số, chưa bảo đảm tìm tối ưu toàn cục của bài toán không lồi. Solver bắt đầu từ coupling đều và chưa thử nhiều điểm khởi tạo.

Phương pháp ghép cấu trúc và bước cân bằng đã có prior art. Pilot chưa đủ bằng chứng novelty hoặc cải thiện truy hồi để thành contribution riêng. Các artifact trước khi sửa solver được giữ trong archive để theo dõi lỗi triển khai.

[Giao thức và nguồn thuật toán](protocol.md) · [Mã pilot](pilot.py) · [Kiểm tra số](numerical-verification.json) · [Điểm từng cặp và log](full-results.zip)
