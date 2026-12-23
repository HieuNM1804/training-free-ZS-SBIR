# Một trục tách được hai miền có giải thích được lỗi giữa hai bản vẽ?

[Can thiệp K và V ở MLP11, đối chứng thứ hạng và lớp đối thủ](mlp-paths.md)

Sketchy Ext‑1, chỉ zero-data. Các phép chẩn đoán dùng nhãn sau khi đã đóng băng embedding. Lượt MVP dùng CLIP ViT-B/32, Kaggle Tesla T4, nhánh `research/sketch-first-hit`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. [Manifest và SHA-256](mvp-firsthit.json).

## Hai chiều của cùng một cặp bản vẽ

Có 35.852 cặp không thứ tự, 2.499 nguồn có ít nhất hai sketch. Với từng cặp, lấy hai khối lượng lỗi A mà bản vẽ kia sửa được và tính hai lần số nhỏ hơn. Nhân trọng số nghịch đảo số bản vẽ cùng nguồn khác, gộp cả hai chiều. Gộp lại theo truy vấn khớp A gốc đến 4,44e−16. Một truy vấn không có bản vẽ lại giữ nguyên trong mẫu số. [Kế hoạch](reciprocal-plan.md) và [số liệu](reciprocal.txt).

Phần cân bằng hai chiều chiếm 29,89% A. Khi buộc cùng ảnh đúng p còn 24,40%, khi thêm điều kiện cùng lớp sai còn 7,03%. Đây là lượng cân bằng về chi phí giữa hai tập đảo hạng rời nhau. Không suy ra số điểm có thể lấy lại. Cặp chênh hơn 10 điểm AP chiếm 78,63% A. Quan sát cuối có phụ thuộc cơ học vì A là thành phần của AP loss.

## Tách ảnh để kiểm tra dự đoán

Tách đôi ảnh đúng theo hàng và tách 24 lớp đối thủ thành hai nhóm 12 lớp. Khi phân tích bỏ hàng photo nguồn khỏi phép đếm trên nửa gallery. Mọi bản sao vẫn có mặt trong đánh giá. Dùng mỗi nửa để dự đoán bên có AP thấp hơn trên nửa đối diện, xét cả hai cách ghép nửa, hòa tính 0,5. Các khoảng 95% từ 5.000 bootstrap theo 25 lớp. Đây là đối chứng nội bộ có thể có ảnh trùng giữa hai nửa, chưa phải kiểm tra tổng quát hóa. [Thiết kế](disjoint-plan.md), [đối chứng 100 đối thủ](tail-plan.md), [kết quả](disjoint.txt).

| Thống kê của một nửa | Độ chính xác dự đoán AP thấp hơn ở nửa kia |
|---|---:|
| Cosine đúng trung bình thấp hơn | 81,96% |
| Cosine sai trung bình cao hơn | 60,64% |
| Cosine 100 ảnh sai đứng đầu cao hơn | 56,97% |
| Biên trung bình đúng trừ sai thấp hơn | 83,60% [81,48%, 85,66%] |
| Trung bình top 100 sai trừ trung bình sai cao hơn | 52,74% [49,47%, 56,18%] |

Hai dòng cuối bất biến với dịch chuyển cosine chung. Đối thủ cụ thể vẫn có thể chi phối một sketch riêng lẻ. Mẫu quan sát là mức khó lặp lại qua danh sách đối thủ đi cùng suy giảm phân biệt lớp.

## Tách miền và tách lớp

[Thiết kế](axis-plan.md) và [23 trạng thái](axis.txt). Tính trục d chuẩn hóa từ trung bình hiệu tâm sketch và photo của 12 lớp đối thủ, mỗi lớp một phiếu. Bỏ lớp đích. Giữ photo cuối cố định. Tính AUC phân biệt hai miền trong lớp đích. Với biên M là cosine đúng trung bình trừ cosine sai trung bình, lấy chênh M giữa hai sketch cùng nguồn ở nửa thứ nhất. Chiếu cả hai phía của tích vô hướng lên d để tính phần đóng góp theo trục. Dùng chênh AP ở nửa còn lại để định hướng và lấy trọng số.

AUC cuối 99,49% [99,15%, 99,77%]. Cosine giữa hai trục dựng từ hai nửa lớp sai là 0,846. Tỷ số tổng trị tuyệt đối có trọng số của phần theo d so với toàn bộ chênh biên là 2,15% [1,51%, 3,02%]. Tỷ số có dấu là −0,36% [−1,22%, 0,46%]. Không thể suy ra mọi hướng miền đều vô hại hay giảm gap không cải thiện retrieval. Biên có hướng tăng 0,09195 qua MLP10, giảm 0,00749 qua attention 11 rồi tăng 0,07266 qua MLP11. Đầu đọc cuối dùng chung có thể ưu tiên tầng muộn. Dùng AP cuối để xác định chiều tạo lợi thế cho trạng thái cuối. Đây là định vị để tạo giả thuyết, chưa xác lập nhân quả.

## MVP và quyết định loại

Ở 2.225 cặp cùng số ô phẳng, phía dành nhiều attention cho ô phẳng hơn có biên thấp hơn 0,02067 [0,00834, 0,03623] và AP tách đôi thấp hơn 4,27 điểm. Mỗi cặp có trọng số bằng nhau ở phép đo này. [Kế hoạch MVP](firsthit-plan.md) kiểm tra khả năng phục hồi khi đưa khối lượng đó tới ô có nét đầu tiên. Giải hệ 49 × 49 trên CPU do bản CUDA không hỗ trợ phép giải này trên T4. Kiểm tra hai cách giải tương đương ở batch đầu và bảo toàn khối lượng trên mọi batch. Lỗi tái lập reader bằng 0.

[Điểm](firsthit.txt) đạt 69,1298 mAP, 76,9701 P@100. So với 69,1590 zero-data, chênh −0,0291 [−0,4801, +0,4381], tăng ở 12/25 lớp. So với 69,3891 lịch sử, chênh −0,2593 [−3,3834, +3,0942]. Loại theo ngưỡng 71,39. Dừng trước ablation và phân rã biên sau can thiệp. Không thể quy lỗi cho khối lượng trên ô phẳng chỉ từ tương quan.

### Chênh lệch đáp ứng trong cặp

Trong 2.225 cặp có cùng số ô phẳng, lấy trung bình trong từng nguồn trước rồi gộp 1.389 nguồn. Chênh AP toàn gallery giữa phía ít và nhiều attention trên ô phẳng là 4,3179 điểm ban đầu và 4,3170 sau can thiệp. Thu hẹp 0,0008 điểm với khoảng bootstrap [−0,2394, +0,2571]. Đây là kiểm tra sau quan sát, khác phép tính theo cặp trên nửa gallery ở trên. Dữ liệu không ủng hộ dự đoán rằng chuyển attention theo đường chạm nét sẽ giúp nhiều hơn cho bản vẽ vốn dành nhiều attention vào vùng phẳng.

### Tái lập

Dùng cache và checkpoint đã xác minh trong manifest. Chạy các module trong `experiments.ext1_pair_replay` theo thứ tự `reciprocal`, `disjoint`, `tail`, `axis` cho chẩn đoán. MVP riêng chạy `python -m experiments.ext1_pair_replay.firsthit e04f01ef40504c31c564b8cfdf6853175ac83488` trên Kaggle. Mã nguồn của lần chấm được xác định bằng SHA-256 trong manifest. Từ gốc worktree chạy `python -X utf8 -m experiments.ext1_pair_replay.verify` để kiểm tra lại thống kê trên CPU từ dữ liệu lưu. Không cần chạy CLIP lại để thực hiện bước này.
