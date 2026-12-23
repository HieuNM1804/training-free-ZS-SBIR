# Nơi ưu tiên của patch và CLS bắt đầu khác nhau

18/12/2026 · research/spatial-vote-mediation tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Sketchy Ext‑1 phát triển. [Kế hoạch và nguồn](route_mediation-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_mediation.py) · [Tổng theo lớp](route_mediation.npz) · [CPU](../../../experiments/ext1_pair_replay/route_mediation_report.py) · [Kết quả và CI](route_mediation.txt)

**Đổi truy vấn attention chỉ tạo một phần nhỏ số lần patch chọn tên khác CLS.** Với 3.982 sketch và 4.198 photo mà các patch theo F chọn tên thứ hai của z thay vì tên đầu của z, cách đọc patch theo N đã chọn cùng tên ấy ở 86,82% [83,10, 89,86] sketch và 84,68% [81,50, 87,62] photo. Các tỷ lệ có điều kiện, không tính trên mọi ảnh. [Đảo chiều thí nghiệm](route_symmetric.md) xác nhận kết luận đa số.

N dùng query CLS đã qua 11 block. F dùng query tính từ CLS ban đầu. Hai đầu đọc patch chỉ lấy value của 49 vị trí với xác suất điều kiện trên các vị trí này, cùng phép chiếu không bias. So sánh hai tên a và b đứng đầu của ảnh theo z, tính cả một nửa chênh log prior. Để kiểm tra ảnh hưởng lên mô hình đầy đủ, thay riêng cách phân bố tổng attention của patch trong mỗi head. Giữ nguyên cạnh CLS tự đọc, value, mọi token trước block 12. Viết $H_i$ cho CLS sau cộng attention, $M_i$ cho đầu ra riêng của MLP trên $H_i$. Trạng thái ij đọc $H_i+M_j$ bằng ln_post, projection và chuẩn hóa gốc. Hai chữ ở đây chỉ **hai thành phần của một ảnh**, khác ký hiệu hai miền trong [MVP](ordered_spatial.md).

| Trạng thái ưu tiên b hơn a trong tập đã chọn | Sketch | Photo |
|---|---:|---:|
| F chỉ đọc patch, tổng mỗi head là 1 theo điều kiện chọn |100%|100%|
| F chỉ đọc patch, dùng tổng thực trên patch của từng head |91,56%|93,04%|
| $H_F$ qua đầu đọc cuối, chưa cộng MLP |41,94%|46,90%|
| FN giữ phản ứng MLP gốc |38,82%|40,59%|
| FF tính lại MLP |28,30%|28,35%|

Từ hàng hai đến ba cùng thay đổi residual, cạnh tự đọc, các bias và cách chuẩn hóa. Không thể quy riêng chênh lệch cho một thành phần trong số đó. Từ FN đến FF, MLP chặn 586 lần đảo ở sketch và 619 lần ở photo, đồng thời tạo thêm 167 và 105 lần. Nếu chỉ xét các lần cuối cùng không đảo, chặn qua MLP chiếm **20,53% [15,05, 27,05] và 20,58% [15,72, 25,96]**. Bác bỏ giả thuyết MLP gây ra đa số thất bại theo tiêu chí đã đặt. Không cộng hoặc trừ các tỷ lệ với mẫu số khác nhau.

Ở 3.457 sketch và 3.555 photo mà N cũng chọn b, tương phản a trừ b ở miền đối diện [sau loại nguồn](route_reversal.md) là −1,000 [−1,390, −0,623] và −0,819 [−1,155, −0,497]. Với 525 sketch và 643 photo chỉ F chọn b, số đo là +0,065 [−0,915, 1,000] và −0,463 [−1,066, 0,223]. Phần có bằng chứng rõ về khả năng chuyển tên giữa miền đã tồn tại khi đọc patch bằng N. Chưa thể suy ra lợi ích mAP khi đưa phiếu đó vào CLS.

Ở các biên logit đã chọn, trung bình qua hai thứ tự thay, hiệu trực tiếp là −0,319 và −0,543, hiệu qua MLP là +0,231 và +0,334. Hai tên được chọn bằng chính đầu ra NN, nên có thể làm sai lệch độ lớn hoặc dấu. [Đối chứng toàn bộ từ](route_symmetric.md) kiểm tra giới hạn này.

Đánh giá lại không dùng prior cũng cho đa số trùng lựa chọn (89,03%, 87,36%) và thiểu số bị MLP chặn (27,86%, 30,88%). 14.179 sketch và 17.100 photo nguyên vẹn, tiền xử lý RGB chuẩn CLIP. Không biến đổi ảnh hay thêm nhánh. Cặp tên, dấu ở FF và số lần đảo so với lần chạy trước khớp trên cả hai miền. Sai số CLS gốc dựng lại tối đa 4,10 × 10⁻⁷. Bootstrap ghép theo 25 lớp, 5.000 lượt seed 42, gallery cố định.
