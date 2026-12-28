# P433 · Đối chiếu trên cặp cùng nguồn và cùng khoảng chênh

Duyệt 35.852 / 34.488 cặp trong 2.500 / 2.100 ảnh nguồn. Đánh giá hậu kiểm DD của P376 theo [kế hoạch](plan.md). Trong mỗi nguồn, lấy trung bình từng nhóm có cùng khoảng chênh rồi trung bình các nhóm. Mỗi nguồn một phiếu. Khoảng tin cậy 95% ghép theo lớp, 10.000 lần, seed 42.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|AP khi n tăng với chênh r ≤0,05|−0,101 [−2,293, 2,103]|+1,486 [−1,451, 4,321]|
|Số nguồn, chênh n|1.525, 2,473|1.357, 2,356|
|AP khi r tăng với cùng n|−0,865 [−2,781, 1,043]|+0,188 [−2,209, 2,586]|
|Số nguồn, chênh r|1.247, 0,123|1.126, 0,121|

Chỉ xét nơi có đối chứng không trùng cặp, chênh AP khi r tăng và n cố định trừ chênh khi r tăng tương đương và n thay đổi là −3,775 [−6,841, −0,909] / −0,447 [−4,137, 3,339]. Không nhất quán. Các CI vẫn rộng, đặc biệt khi chia cho độ chênh r nhỏ. Không kiểm chứng được hiệu ứng tăng AP độc lập của r hay n trên cả hai split. Không suy ra nguyên nhân do nét hoặc thang đo. Không dùng thủ thuật phóng to hình hoặc thay mã vị trí. Tái lập với report.py sau P431, P376, P291 và P288. Xem [số liệu, CI, độ phủ](paired.csv).

Đính chính về tính mới. [P252](../P252/README.md) đã thử log bội số cả ở block đầu và kéo dài đến 11 block, tham chiếu thêm lịch sử a11fdf2c. [P429](../P429/README.md) là đối chứng với DD, bổ sung tương tác với block 12. Không coi đó là cơ chế mới.
