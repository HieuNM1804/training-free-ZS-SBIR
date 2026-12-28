# P204 · Dịch cuối của LayerNorm thay đổi độ tập trung và thứ hạng

**Lỗi đang kiểm tra.** Cùng một sketch, khi thêm dịch cuối của LayerNorm vào thông điệp 49 patch, mAP@all giảm 4,951 điểm với căn xác suất R. Với xác suất chuẩn hóa U, thay đổi là +0,150 điểm. Thay dãy giá trị logit trong khi giữ thứ tự token tái hiện phần lớn tương tác. Đổi thứ tự riêng không tái hiện được. Chưa phân biệt được tác động co giãn đồng đều với thay đổi tương quan giữa các khoảng cách logit. Phép thử tiếp theo phải tách hai phần này và giữ nguyên đường đọc ảnh khi hoán đổi miền.

## Phạm vi và phép thử

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo giữ nguyên mọi bản trùng. Mỗi lượt dùng một ảnh RGB, cùng CLIP ViT-B/32 đóng băng, 32.875 token gốc với tiền tố theo miền. Không ảnh seen, học, TTA hay thống kê gallery lúc trích đặc trưng. Mỗi điểm là một cosine. KD-SBIR trên Kaggle offline. CI95 ghép cụm 25 lớp, 10.000 lượt, seed 42. Hai giả thuyết đã khóa trong plan.md. Chỉ chẩn đoán, chưa có chứng cứ chuyển giao.

Với z là tích vô hướng với từng token, R = √softmax(100z) = unit(exp(50z)), U = unit(softmax(100z)) = unit(exp(100z)). R và U tương đương hai hệ số logit trước chuẩn hóa L2. Không nhận phần này là thuật toán mới. FP đọc trực tiếp thông điệp với truy vấn cố định. Route khôi phục bias, residual CLS và MLP cuối. Best201 dùng sketch R-FP và photo U-FP. Best202 giữ sketch và dùng photo R-Route. PhotoNoL chỉ bỏ dịch cuối phía photo của Best202.

| Cấu hình | mAP@all | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Qproj | 70,186 | 78,325 |
| P01 | 70,326 | 78,678 |
| Psham | 70,353 | 78,495 |
| RFP | 75,318 | 77,222 |
| UFP | 73,031 | 75,095 |
| RL | 70,367 | 73,408 |
| UL | 73,180 | 75,338 |
| RNorm | 74,292 | 76,762 |
| UNorm | 74,405 | 76,177 |
| RAdd | 72,934 | 75,430 |
| UAdd | 72,107 | 74,437 |
| ROrder | 73,857 | 76,016 |
| UOrder | 71,598 | 73,816 |
| RShape | 71,362 | 74,512 |
| UShape | 74,412 | 76,390 |
| Best201 | 75,783 | 78,800 |
| Best202 | 76,763 | 79,489 |
| PhotoNoL | 73,960 | 79,492 |

## Tách cơ chế ở sketch

Giữ photo R-FP. Đặt G = mAP(U) − mAP(R). L thêm dịch d vào đặc trưng h sau chiếu và chuẩn hóa lại. Norm chỉ thay mẫu số bằng ‖h+d‖. Add chỉ cộng d ở tử số. Shape lấy dãy logit đã sắp của L đặt vào thứ tự token của FP. Order giữ dãy giá trị FP và lấy thứ tự của L. Hai phân rã Shapley dưới đây đều giải thích cùng 5,101 điểm thay đổi G [4,063 đến 6,264]. Không cộng chéo hai phân rã.

| Can thiệp | Δ R | Δ U | Δ G | CI95 của Δ G |
|---|---:|---:|---:|---:|
| Mẫu số | −1,797 | +1,224 | +3,021 | [2,396 đến 3,719] |
| Tử số | −3,154 | −1,074 | +2,080 | [1,487 đến 2,786] |
| Dãy giá trị | −3,722 | +1,482 | +5,205 | [3,930 đến 6,675] |
| Thứ tự | −1,228 | −1,332 | −0,104 | [−0,695 đến 0,450] |

Norm trừ Add trên G là +0,941 [0,224 đến 1,682], dương 18/25 lớp. Mẫu số giải thích nhiều hơn cho chênh lệch R và U, còn riêng phần mất mAP ở R lớn hơn ở tử số. Shape trừ Order trên G đạt +5,309 [3,636 đến 7,233], dương 23/25 lớp. Hai điều kiện đã đăng ký đều đạt. Chênh tương ứng trên số trúng top 200 là +8,908 [5,446 đến 12,928] mỗi sketch. Trên trọng lượng lỗi sâu của CLIP và FP được sửa, ước lượng lấy mẫu là +0,169 [−0,057 đến 0,438]. Dấu trung bình đạt điều kiện khóa nhưng CI chứa 0.

## Kiểm tra thứ hạng

| A so với B | Δ mAP@all | CI95 ghép lớp | Cặp sửa | Cặp hỏng | Vào 200 | Ra 200 |
|---|---:|---:|---:|---:|---:|---:|
| RL-RFP | -4,951 | [-8,101 đến -2,171] | 1060774531 | 3351319959 | 523408 | 641218 |
| UL-UFP | +0,150 | [-2,102 đến 2,243] | 2123942160 | 1877368790 | 574430 | 563383 |
| Best202-PhotoNoL | +2,803 | [1,539 đến 4,128] | 4271970532 | 2609034618 | 593038 | 579236 |
| Best202-Best201 | +0,980 | [-0,097 đến 2,019] | 3031335997 | 3852112110 | 1092284 | 1077916 |
| Best202-RFP | +1,445 | [0,254 đến 2,600] | 2443749060 | 3062511209 | 989180 | 930475 |
| Best202-Psham | +6,410 | [4,031 đến 8,849] | 4491410653 | 3268415964 | 1022330 | 958815 |
| Best202-CLIP | +46,602 | [40,801 đến 52,541] | 28682825438 | 3489507937 | 1678132 | 619056 |

Cặp tính theo thứ tự KD kể cả đồng điểm. Giữ dịch phía photo có lợi cho AP toàn bảng ở 19/25 lớp. Riêng nhóm ảnh đúng có hạng CLIP gốc sau 1.000 đóng góp 2,103 trong 2,803 điểm. ΔmAP@200 là −0,003 [−0,669 đến 0,663]. Đường đọc phía photo khác sketch nên chưa thể quy hai dấu trái nhau cho riêng miền ảnh.

## Phân biệt ảnh nguồn trong cùng lớp

Phân tích bổ sung sau chấm, xem source_check.py và source.json. Evaluator đối chiếu 2.500 ảnh nguồn với từng ảnh cùng lớp khác, hòa tính nửa điểm. So với PhotoNoL, Best202 đưa ảnh nguồn lên trung bình 135,25 bậc toàn bảng nhưng xác suất thắng trong lớp chỉ tăng 0,137 điểm phần trăm [−1,307 đến 2,055]. Trên 6.075 trong 11.154 sketch có AP tăng, xác suất này giảm. So với Best201, xác suất thắng tăng 2,560 điểm phần trăm [0,997 đến 4,171]. So với FP, chênh là −0,920 [−3,396 đến 1,220]. Không suy diễn mAP lớp thành khả năng truy hồi đúng từng cá thể.

## Quyết định và tái lập

Giữ Best202 để đối chứng. Mức tăng +0,980 so Best201 chưa đạt +2,0. ClearCLIP và Gandelsman và cộng sự ở P202 gợi ý tách residual và attention. Ở đây chỉ có bằng chứng tương tác qua chuẩn hóa và đọc token. Chưa có thuật toán mới. Không mở Ext‑2 hoặc TU.

Hai T4 chạy 4.641 và 4.496 giây cho 20 cấu hình. Dựng chỉ mục và khởi động 103 và 89 giây, đỉnh 10.058.369.536 byte mỗi GPU. Trung vị 440 và 421 ms cho một truy vấn với toàn bộ cấu hình. Chạy launch.py, pull.py --watch, finish.py rồi source_check.py trong môi trường dự án. Đối chiếu mã phiên chạy 40b5c781, hai gói bằng chứng và 142 đoạn, sai lệch tối đa 0 trên 11 đối chứng chung P203 × 4 chỉ số. Khi hoán vị gallery, điểm theo ID khớp tuyệt đối. 24 phép so có vị trí khác nhau trong top 200 do hòa. Tập top 200, AP và AP@200 trong các phép kiểm tra không đổi. Chưa đạt bất biến tuyệt đối thứ hạng.
