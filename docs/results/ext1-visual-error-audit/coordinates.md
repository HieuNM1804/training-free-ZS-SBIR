# Vì sao đổi trục giữ nguyên cosine nhưng làm đổi hiệu quả của phép căn có dấu?

**Kết luận.** Trên Ext‑1, giữ trục gốc CLIP có lợi khi tính căn có dấu từng phần tử. Lợi thế trục gốc còn lớn hơn nếu chỉ dùng vector toàn ảnh. Tín hiệu này không đặc thù cho phép gộp theo vị trí của [đối chứng 71,183](bilinear-results.md). Liên hệ với lỗi mạnh nhất khi xếp các chiều theo chuẩn cột đầu đọc sau value. [Ứng viên thứ 14](routed-results.md) kiểm tra lời giải thích này trực tiếp.

## 1. Hai phép đổi cơ sở không phụ thuộc ảnh

Giữ nguyên mọi đặc trưng ngoài việc biểu diễn cả hai miền trong một cơ sở trực chuẩn đã định trước. Phép biến đổi không cần ảnh, nhãn, mẫu tham chiếu hoặc huấn luyện. Đây là chẩn đoán bất biến, không đưa phép đổi cơ sở vào ứng viên và không lấy trung bình điểm. Đối chiếu [kế hoạch](coordinates-protocol.md) với [nghiên cứu về các trục biểu diễn](https://mcdermottlab.mit.edu/papers/Khosla_etal_2026_privileged_axes.pdf).

Với hai vector x và y cùng nhân ma trận trực giao U, tích vô hướng không đổi. Mọi đóng góp theo vị trí trong [chẩn đoán trước](direction.md) cũng không đổi. Tuy nhiên, với căn có dấu theo từng phần tử là h, nói chung $h(U^\top C U)\ne U^\top h(C)U$. Riêng khi hoán vị và đổi dấu từng trục, phép biến đổi giao hoán. Các kiểm tra GPU đã xác nhận các đẳng thức trên một mẫu trực tiếp. Trên CPU kiểm tra cả hai ma trận 512 × 512 từ tệp lưu với dung sai trực chuẩn $10^{-12}$.

| Cơ sở | Căn có dấu trên tích ngoài toàn ảnh | Căn có dấu trên moment của sketch |
|---|---:|---:|
| Gốc CLIP | 70,196 | 71,183 |
| Sylvester–Hadamard | 68,675 | 70,142 |
| Trực chuẩn từ Gauss, seed 42 | 68,556 | 69,978 |

Bảng là mAP. Phía photo luôn dùng tích ngoài toàn ảnh. Khi cả hai phía dùng tích ngoài toàn ảnh, căn có dấu trên ma trận tương đương lấy căn có dấu các tọa độ vector, chuẩn hóa L2 rồi bình phương cosine. Không dùng căn hai lần. Đã đối chiếu mã tối ưu với ma trận đầy đủ trên những lô kiểm tra, sai số dưới 0,00000033.

| Hiệu gốc trừ đối chứng | Moment [95%] | Toàn ảnh | Hiệu tương tác [95%] |
|---|---:|---:|---:|
| Hadamard | +1,041 [+0,395, +1,653] | +1,520 | −0,479 [−0,894, −0,059] |
| Trực chuẩn từ Gauss | +1,205 [+0,602, +1,780] | +1,640 | −0,435 [−0,779, −0,028] |

Hiệu tương tác bằng cột moment trừ cột toàn ảnh trước khi làm tròn. Hai khoảng tương tác cùng âm. Lợi ích của trục gốc tồn tại cả ở vector toàn ảnh. Kết quả có điều kiện trên hai cơ sở cụ thể này, không ước lượng kỳ vọng trên mọi phép xoay. [Số liệu](coordinates.csv) · [Đối chiếu](coordinates-effects.csv).

## 2. Những chiều nào có tải cao hơn ở lỗi?

Trên đúng thứ tự cosine fixed-prefix, tính đóng góp mỗi chiều theo hai cách. Cách thứ nhất là chênh lệch cosine trung bình đúng trừ sai cho một truy vấn. Cách thứ hai là chênh lệch sai trừ đúng trên các cặp xếp ngược với trọng số phần mất AP. Dùng [hệ số theo hạng tăng dần](axis-protocol.md) trung bình bằng 0,5. Chỉ số tải bằng tổng đóng góp nhân hệ số chia tổng đóng góp chưa nhân. Các số hạng có dấu nên chỉ số không phải xác suất. Kiểm tra trên đủ 14.179 truy vấn cho cùng tổng gốc ở cả ba cơ sở, trung bình lần lượt 0,326638 và 0,018007.

**Làm rõ phép chiếu.** Chuẩn cột trong phép đo này tính từ B, ánh xạ 768 → 512 bắt đầu **sau** khi CLIP đã tạo value. Trong [chẩn đoán dịch chuyển](shift.md), toán tử còn gồm phép tạo value ở phía trước B. Ký hiệu M trong kế hoạch phân tích theo chiều chỉ phần đầu đọc sau value như mã [axis.py](../../../experiments/ext1_visual_error_audit/axis.py) đã chạy. Hai toán tử khác nhau.

| Hạng theo | Phân biệt lớp | Lỗi | T gốc [95%] | T gốc trừ T Hadamard [95%] | T gốc trừ T Gauss [95%] |
|---|---:|---:|---:|---:|---:|
| Độ lớn từng chiều sketch | 0,8235 | 0,8749 | 0,0514 [0,0205, 0,0841] | 0,0462 [0,0069, 0,0854] | 0,0551 [0,0179, 0,0928] |
| Độ lớn từng chiều photo | 0,8221 | 0,8880 | 0,0659 [0,0272, 0,1028] | 0,0652 [0,0162, 0,1192] | 0,0683 [0,0265, 0,1134] |
| Chuẩn cột B | 0,5459 | 0,6782 | 0,1323 [0,0283, 0,2329] | 0,1097 [0,0134, 0,2036] | 0,1265 [0,0250, 0,2362] |

T bằng tải ở lỗi trừ tải ở tín hiệu phân lớp. Tất cả chín cận dưới dương. Giá trị điểm lớn nhất thuộc về chuẩn cột. Phép thử chưa so sánh thống kê độ lớn ba T với nhau và không chứng minh rằng giảm biên độ những chiều lớn là tối ưu. Chỉ số chuẩn cột tính được từ trọng số CLIP mà không cần nguồn dữ liệu ngoài. [APE](https://arxiv.org/abs/2304.01195) là tiền lệ về phân biệt chiều trong CLIP với ví dụ hỗ trợ. Phép đo ở đây dùng nhãn chỉ sau khi chấm.

Các khoảng dùng 50.000 mẫu bootstrap ghép cặp theo 25 lớp, seed 42, Bonferroni cho bốn phép thử phần 1 và riêng chín phép thử phần 2. Chỉ dùng Ext‑1 để phát triển. [Bảng theo cơ sở](axis.csv) · [Chín đối chiếu](axis-contrasts.csv) · [Tái lập](reproduce-direction.md)
