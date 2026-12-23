# Đổi độ đo trên từ điển CLIP cho truy hồi sketch–photo

[Đối chứng cùng hướng và ảnh nguồn](refine_audit.md) · [Phụ thuộc tên đúng](refine_pivotal.md) · [API và cách tái lập](refine_replay.md)

18/12/2026 · Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle Tesla T4. [Kế hoạch trước khi chấm](refine_measure-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_measure.py) · [Đối chứng](../../../experiments/ext1_pair_replay/refine_control.py) · [Dữ liệu](refine_measure.npz) · [Dữ liệu p](refine_control.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_measure_report.py) · [Bảng](refine_measure.txt)

**78,014 mAP@all và 80,176 P@100.** Đạt điều kiện sàng lọc đã đặt trên Ext‑1. Chưa có kiểm chứng độc lập. Đây là phương pháp dùng tên, thay toàn bộ đầu đọc cũ. Mỗi ảnh chỉ đi qua ViT-B/32 một lần. Phần hình ảnh là CLS gốc đã chiếu và chuẩn hóa. Không dùng R, B1, W0 hay thống kê gallery làm đầu vào. Không dùng ảnh seen, biến đổi tăng cường, xóa ảnh trùng hoặc xếp hạng lại.

## Vấn đề đo được

Trên [17 lớp có từ phổ biến nhất trùng nhau ở W0](support_split.md), mở rộng đều bảng từ làm giảm 4,520 điểm. Trên 8 lớp còn lại, tăng 11,628 điểm. Khi cho mỗi từ cùng tiên nghiệm, 601 tên vật thể chỉ chiếm 1,81% tổng khối lượng. Khi cấp hai tập cùng khối lượng nhưng nhân hai posterior thông thường, tiên nghiệm của một từ xuất hiện hai lần trong tử. Mỗi từ thuộc danh sách 601 nhận tỷ trọng cao gấp 54,11 lần một từ mở rộng trong một miền, và khoảng 2.928 lần trong tích khi bằng chứng ngang nhau. Hai lựa chọn có thể lần lượt làm chìm tên vật thể đã có và làm yếu từ mới cần dùng.

## Một vector cho mỗi ảnh

Dùng 601 tên Open Images (O) và mọi từ đơn a–z khớp qua tokenizer CLIP, mỗi chuỗi token văn bản xuất hiện một lần. Phần bổ sung E có 32.520 phần tử. Chỉ tập văn bản được kiểm tra sự trùng lặp. Giữ nguyên một template cho từng miền như W0, “a drawing of a {t}.” và “a photo of the {t}.”. Đặt khối lượng O và E bằng nhau, phân bổ đều trong mỗi tập. Đây là giả định thiết kế đã khóa trước phép thử. Không có chứng cứ cho thấy đó là phân bố thật. 

$$
\mu_w=1/(2|G_w|),\quad G_w\in\{O,E\}, \qquad L_x(w)=\exp(100\langle x,t_w\rangle)
$$
$$
p_x(w)=\frac{\mu_w L_x(w)}{\sum_v \mu_v L_x(v)},\qquad z_x(w)=p_x(w)\sqrt{\mu_{\min}/\mu_w}
$$
$$
z_q^\top z_g=\mu_{\min}\frac{\sum_w\mu_w L_q(w)L_g(w)}{(\sum_w\mu_w L_q(w))(\sum_w\mu_w L_g(w))}.
$$

Hệ số chung giữ điểm trong khoảng của evaluator. Chỉ tính một tích vô hướng. Khi nhân z, một từ ẩn dùng chung được đếm tiên nghiệm một lần. Diễn giải thành tỷ số khả dĩ cần giả định logit đã hiệu chỉnh và hai ảnh độc lập có điều kiện theo từ ẩn. Chưa có kiểm chứng cho các giả định đó. Viết theo nhóm, điểm vẫn phân rã thành tổng của hai tích với cùng chuẩn hóa trên toàn bảng. Cần so với đối chứng đơn giản trước khi coi đây là một phát hiện mới.

Chi phí trích mỗi ảnh gồm encoder và khoảng 33.121 × 512 phép nhân cộng với text đã tính trước. Mỗi descriptor float32 chiếm 132.484 byte. Gallery tốn khoảng 2,11 GiB. Truy hồi chính xác tốn 33.121 phép nhân cộng cho một cặp. Các phép thử lưu đủ 14.179 truy vấn và 17.100 ảnh. Không đổi evaluator để né điểm hòa.

## Kết quả ghép cặp

| Đối chứng | mAP | Chênh mAP | CI95 | Lớp tăng |
|---|---:|---:|---:|---:|
| B1, 601 tên, β=30 |68,803|+9,211|[5,612, 13,245]|22/25|
| W0 |74,587|+3,426|[0,192, 7,616]|16/25|
| B1 × W0 lưu sẵn |74,668|+3,346|[0,616, 6,883]|13/25|
| Hợp 33.121 tên đồng đều |75,190|+2,824|[0,616, 4,946]|18/25|
| Cùng μ, lưu p |74,037|+3,977|[0,577, 8,447]|13/25|
| Sàng lọc bằng mạo từ |76,870|+1,143|[−1,073, 2,952]|19/25|

Bootstrap 5.000 lần theo 25 lớp truy vấn, seed 42, trọng số từng truy vấn, gallery cố định. Không hiệu chỉnh sau nhiều hướng tìm kiếm. Cận mAP do hòa điểm là [78,000, 78,028]. Trong kịch bản bất lợi nhất cho cả hai phía, chênh với p vẫn +3,963 [0,567, 8,431]. CI của chênh tổng thể với tích cũ vượt 0 nhưng cận dưới chưa vượt +1,5. Ngưỡng tăng 1,5 áp dụng cho ước lượng điểm.

| Nhóm đã xác định bằng W0 | mAP | So W0 | So hợp đều | So p |
|---|---:|---:|---:|---:|
| 17 lớp trùng từ phổ biến nhất |82,638|+0,169|+4,689|+0,053|
| 8 lớp lệch |68,062|+10,438|−1,191|+12,423|

Hai lợi ích đến từ hai nhóm khác nhau. Ở nhóm 17 lớp, hiệu với hợp đều có CI [2,896, 6,621]. Ở nhóm 8 lớp, hiệu với p có CI [2,402, 25,094]. Các hiệu với W0 ở 17 lớp và với hợp đều ở 8 lớp chưa tách khỏi 0. Các nhóm được phát hiện trên cùng tập phát triển. Không sử dụng việc chia nhóm cho thuật toán.

## Giới hạn và tính mới

- Với một tọa độ có cùng likelihood được tách thành nhiều bản có tỷ lệ khối lượng cộng lại bằng một, tử và mẫu chưa nhân hệ số chung giữ nguyên. Nếu tự đếm lại số tên rồi trải đều trong nhóm thì khối lượng gốc thường không còn được bảo toàn. Ví dụ số trong [bảng kiểm tra](refine_measure.txt) cho chênh tối đa 0 khi bảo toàn, 0,779 khi đếm lại. Tính bất biến có điều kiện này không chứng minh bất biến với đồng nghĩa, BPE hay mọi thay đổi của danh sách.
- Trong [Johnson và cộng sự, ICLR 2023, phụ lục về positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=19), ánh xạ của một quan sát có thành phần bằng posterior chia căn tiên nghiệm. Đây là tiền lệ trực tiếp của công thức. [Tosh và cộng sự, ALT 2021](https://proceedings.mlr.press/v132/tosh21a/tosh21a.pdf) phân tích tỷ số mật độ hai góc nhìn. [CLIP](https://proceedings.mlr.press/v139/radford21a.html) cung cấp hai encoder. Ba nguồn này giải thích cơ chế dùng ở đây.
- [Rasiwasia và cộng sự](https://www.mit.edu/~rplevy/papers/rasiwasia-etal-2010-acm.pdf) đã dùng các vector posterior cùng hệ tọa độ cho hai miền trong truy hồi. Phần thích nghi cần đánh giá ở đây là cách đặt độ đo trên hai nguồn từ của CLIP và tác động trái chiều lên lỗi thứ hạng của sketch–photo. Bản thân phép chia căn prior chưa đủ tính mới cho một bài báo.
- [Phân tích theo lớp](ext1_status.txt) cho thấy chỉ 13/25 lớp tăng so với tích cũ, trung vị +0,066 điểm. Hai lớp windmill và volcano đóng góp 2,241 trong 3,346 điểm. Kết quả là bằng chứng phát triển để tiếp tục bác bỏ giả thuyết. Chưa thể coi đây là lời giải cho khoảng cách hình học giữa hai miền.

## Nguồn của mức tăng

Đóng góp trên từng nhóm bằng tổng Δ AP của các truy vấn trong nhóm chia cho 14.179, nhân 100. Với hợp đồng đều, nhóm đã khớp từ đóng góp +3,202 điểm và nhóm lệch từ −0,378. Khi so với p, nhóm đã khớp chỉ đóng góp +0,036 còn nhóm lệch đóng góp +3,941. Vì thế mức hơn hợp đồng đều và mức hơn p cần hai cách giải thích khác nhau. Chênh với tích B1 × W0 chia thành +0,627 và +2,719. Dữ liệu có trong [bảng ghép](refine_measure.txt).

[CHiLS](https://proceedings.mlr.press/v202/novack23a.html) mở rộng các lớp đã cho bằng lớp con và ánh xạ dự đoán về lớp cha. [SpLiCE](https://proceedings.neurips.cc/paper_files/paper/2024/hash/996bef37d8a638f37bdfcac2789e835d-Abstract.html) phân rã đặc trưng CLIP thành các khái niệm thưa. Trong thí nghiệm này, cả sketch và photo đều được mã hóa trên một bảng cố định không lấy từ danh sách lớp đánh giá. Việc bất kỳ lớp đánh giá nào cũng có thể được gọi tên trực tiếp là một yếu tố cần kiểm soát. Đó là giới hạn của diễn giải về khoảng cách sketch–photo, kể cả khi quy trình tạo từ điển hợp lệ.

[Đầu đọc và quy trình tái lập](refine_replay.md).
