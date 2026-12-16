# Tương tác giữa các head trong phép so ảnh

## Chẩn đoán

Chỉ xét kết quả của CLIP fixed-prefix zero-data gốc trên Ext‑1. Gọi $y_h=\sum_i a_{hi}v_{hi}$, $B_h$ là khối 64 hàng ứng với head $h$ của toán tử đầu ra đã gộp phép chiếu, trừ trung bình kênh, hệ số LayerNorm cuối và phép chiếu thị giác. Đặt $u_h=y_hB_h/\|\sum_k y_k B_k\|$. Mỗi cặp truy vấn và photo thỏa mãn

$$
\cos(q,p)=\sum_h \langle u_h(q),u_h(p)\rangle+\sum_{h\ne k}\langle u_h(q),u_k(p)\rangle .
$$

Mỗi hạng sử dụng chuẩn của vector đầy đủ. [Phép tính](../../../experiments/ext1_visual_error_audit/head_accounting.py) kiểm tra tổng trực tiếp cho từng query với dung sai $4\times10^{-6}$. Không có thao tác chọn head theo nhãn.

| Trung bình | Tổng | Cùng head | Khác head |
|---|---:|---:|---:|
| Cosine với ảnh khác lớp | 0,12061 | 0,16341 | −0,04280 |
| Lợi thế của ảnh cùng lớp khác nguồn so với ảnh khác lớp | 0,32657 | 0,22230 | 0,10427 |
| Lợi thế của photo nguồn so với photo khác cùng lớp | 0,04490 | 0,03114 | 0,01376 |
| Chênh ảnh sai trừ ảnh đúng trên các cặp đảo, có trọng số AP | 0,05839 | 0,05357 | 0,00482 |

Dòng cuối chia tổng chênh lệch có trọng số cho tổng khối lượng lỗi. Ở hai dòng so sánh trong lớp, mỗi truy vấn loại duy nhất hàng photo nguồn khỏi nhóm photo khác khi **tính kỳ vọng của nhóm đối chứng**. Mọi ảnh vẫn ở nguyên trong bảng xếp hạng.

Các tích chéo đóng góp 31,93% [28,51, 35,18] lợi thế phân lớp và 8,25% [−12,22, 27,21] chênh lệch cosine của các cặp bị đảo. Hiệu hai tỷ trọng là **23,67 điểm phần trăm** [2,86, 46,61], giữ dấu dương khi lần lượt bỏ một trong 25 lớp, biên độ 17,87 đến 28,44. Đây là tỷ lệ đại số, có thể âm khi các head triệt tiêu nhau. Không diễn giải thành tỷ lệ AP. Dùng bootstrap cụm lớp 5.000 lần, seed 42, chỉ để thăm dò. Chọn cặp đã sai theo tổng cosine có thể tạo thiên lệch khi phân tích thành phần.

Một kiểm tra khác xét ma trận $W_V^\top B$ đáp ứng với dịch chuyển chung tại mọi patch đã chuẩn hóa. Khóa của mỗi head thay đổi cùng lượng nên xác suất đọc bất biến. Chia 512 hướng riêng phải theo tám nhóm 64 hướng, chỉ để mô tả phổ. Nhóm có giá trị kỳ dị lớn nhất mang 41,30% [37,22, 45,28] lợi thế phân lớp và 67,30% [54,91, 80,28] chênh lệch tại các cặp sai. Điều này cảnh báo rủi ro khi khuếch đại các hướng mạnh, đồng thời việc xóa cả nhóm sẽ bỏ nhiều thông tin lớp. Không dùng ranh giới phổ này để chọn phương pháp.

## Giả thuyết khóa trước MVP

Nếu sự đồng thuận của các head mang phần lớn bằng chứng phân biệt hữu ích trên những cặp khó, có thể thay không gian đọc bằng biểu diễn chỉ giữ những hướng mà nhiều head củng cố lẫn nhau. Toán tử tích chéo tự nó không xác định dương, nên tìm ma trận nửa xác định dương gần nó nhất theo chuẩn Frobenius.

$$
\begin{aligned}
G &= BB^\top,\quad C = G-\operatorname{blockdiag}(B_h B_h^\top)\\
C &= U\operatorname{diag}(\lambda)U^\top\\
P &= U_{+}\operatorname{diag}(\sqrt{\lambda_{+}})\\
f(x) &= \operatorname{Norm}([y_1,\ldots,y_{12}]P).
\end{aligned}
$$

$P$ tính một lần từ trọng số CLIP đóng băng, chỉ giữ trị riêng dương. Không chọn số chiều. Mỗi ảnh có một vector và sử dụng cosine thông thường. Phép chiếu PSD đưa trở lại một phần trên đường chéo, nên không đồng nhất cosine mới với tổng tích chéo có dấu. Không cộng điểm của mô hình cũ.

**Tiền lệ.** [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916) đã phân rã biểu diễn CLIP theo head. [SITH](https://arxiv.org/abs/2603.24653) phân tích phổ ma trận value–output trong từng head. [IsoCLIP](https://arxiv.org/abs/2603.19862) nghiên cứu ảnh hưởng của phép chiếu thị giác và văn bản đến truy vấn cùng miền. [Discovering Attention Head Interactions](https://ieeexplore.ieee.org/abstract/document/11697664) đã nghiên cứu hợp tác và can nhiễu giữa head. [Định lý chiếu PSD](https://nhigham.com/2021/01/26/what-is-the-nearest-positive-semidefinite-matrix/) cũng là kết quả đã biết. Phần cần kiểm chứng là dùng các tích chéo của chính toán tử đọc để xác lập không gian cosine cho SBIR mà không cần dữ liệu ngoài.

**Tiêu chuẩn.** Đo độc lập trên 14.179 × 17.100 cặp. Bỏ nếu dưới 71,39 mAP hoặc cận dưới bootstrap ghép cặp với một trong hai mốc không dương. Nếu vượt ngưỡng, so với phép hoán vị cố định hàng trước khi chia khối, cùng seed 42, rồi hoàn nguyên vị trí trước khi đọc. Bác bỏ giả thuyết nếu cấu trúc đúng của head không hơn đối chứng hoán vị một cách ổn định.

## Kết quả

**Loại.** Có 327 trị riêng dương trong 768 chiều. Kiểm tra tổng phần dương trừ âm dựng lại đúng ma trận tương tác. Sai số khôi phục embedding gốc dưới $2,05\times10^{-7}$. [MVP](../../../experiments/ext1_visual_error_audit/mvp/cross.py) đạt **68,207 mAP** và 76,344 P@100, chênh −0,952 [−1,612, −0,349] so với zero-data và −1,182 [−4,068, +1,860] so với mốc lịch sử. 7/25 lớp có AP tăng so với zero-data. Tương tác chéo chứa tín hiệu lớp trong cosine cũ nhưng phép chiếu sang phần dương không bảo toàn được lợi ích đó. Không thử chỉnh tỷ lệ đường chéo.
