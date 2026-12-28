# P431 · Độ trải của sketch khi ghép cùng ảnh nguồn

Chẩn đoán DD từ 14.179 / 12.694 sketch P376, 17.100 / 12.552 photo giữ trùng. Lấy embedding conv1 từ cùng CLIP trên Kaggle. Đếm n vị trí có embedding chỉ xuất hiện một lần, tính độ trải RMS r quanh trọng tâm những vị trí đó và độ lệch trọng tâm so với tâm lưới. Đây là đại lượng thay thế. Không dùng nhãn hay ảnh nguồn để tạo vector. Mỗi cặp gồm nhóm cao nhất trừ nhóm thấp nhất trong cùng nguồn. Nếu nhiều giá trị n cho cùng nguồn thì lấy trung bình chênh lệch để giữ một phiếu cho mỗi nguồn. CI 95% bootstrap ghép lớp seed 42, 10.000 lần.

|Chênh AP, CI 95%|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Nhiều trừ ít vị trí riêng|+4,502 [1,344, 7,549]|+7,719 [4,008, 11,358]|
|Rộng trừ hẹp|+5,308 [2,691, 7,922]|+8,278 [4,629, 11,823]|
|Rộng trừ hẹp, cùng n|−0,780 [−2,771, 1,135]|+0,022 [−2,482, 2,447]|
|Lệch tâm nhiều trừ ít|−0,055 [−1,797, 1,704]|+1,220 [−0,350, 2,767]|

Không đạt điều kiện để thử chuẩn hóa vị trí. Khi giữ n, số nguồn có cặp giảm từ 2.499 / 2.100 xuống 1.247 / 1.126 và độ tương phản r giảm từ 0,698 / 0,725 xuống 0,129 / 0,127 ô. Không thể quy toàn bộ suy giảm chênh AP cho n. Hình dạng, chi tiết và người vẽ còn thay đổi. Chênh AP giữa hai nhóm không phải mức tăng của phương pháp.

Tái lập bằng start431.py geometry431a, fetch.py, report.py sau P288, P291 và P376. Mã thứ tự truy vấn, model, nhãn và cặp nguồn được kiểm tra. [Số liệu](geometry.csv), [Kế hoạch](plan.md).
