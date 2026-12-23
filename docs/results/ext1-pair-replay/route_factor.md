# Khi mức tương tác của AP vẫn lớn dù tương tác tại log điểm bằng 0

18/12/2026 · research/spatial-vote-mediation tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](route_factor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_factor.py) · [Số liệu](route_factor.npz) · [Báo cáo](../../../experiments/ext1_pair_replay/route_factor_report.py) · [Bảng](route_factor.txt) · [Đối chiếu bằng ví dụ nhỏ](../../../experiments/ext1_pair_replay/check_route_factor.py)

**Chỉ từ tương tác +4,524 điểm AP chưa thể kết luận hai đường của CLIP cần được sửa đồng thời.** Đặt phần tương tác trong bảng log điểm bằng 0 ở từng cặp sketch–photo, tính lại thứ hạng từ đầu, vẫn còn +4,409 [3,129, 5,882], dương ở cả 25 lớp. Đây là một phản chứng đối với cách đọc kết quả ablation. Đó không phải mức tăng mAP của thuật toán.

## Phản ví dụ nhỏ

Một sketch, một photo cùng lớp và một photo khác lớp. Ở bốn trạng thái [NN, FN, NF, FF](route_mediated_ap.md), đặt chênh log điểm ảnh đúng trừ ảnh sai lần lượt là 1, 4, −1, 2. Đổi H thêm 3 và đổi M trừ 2, độc lập với nhau. Tổng ở hai đường chéo đều bằng 3. AP lần lượt là 1, 1, 1/2, 1. Tương tác AP bằng 1/2. Hiệu ứng đổi hạng xuất hiện khi một biên đi qua 0.

## Loại từng nguồn tạo ra tương tác

Với $w=(1,-1,-1,1)$, $I(X)=w^\top X$ và $P(X)=X-wI(X)/4$. P là nghiệm bình phương tối thiểu giữ trung bình, giữ hai hiệu chính, triệt tiêu tương tác. Áp dụng cho bốn vector CLS cùng ảnh sau chuẩn hóa, không chuẩn hóa lại. Vì mỗi tổ hợp trước ln_post đã là tổng của H và M, phần thay đầu tiên đo ảnh hưởng của các bước phi tuyến khi đọc tổng đó. Nhân text là tuyến tính. Tiếp theo tách hai số hạng biến đổi theo photo trong log điểm z.

$$
A(L)=\log\sum_t\mu_t\exp L_t,\qquad
\log s(q,g)=\log\mu_{\min}+ A(L_q+L_g)-A(L_q)-A(L_g).
$$

$A(L_q)$ là hằng số khi xếp hạng. Loại phần tương tác của số hạng chung và số hạng riêng photo, lấy trung bình hai thứ tự thay. Sau bước cuối, mọi log điểm của bốn hệ trong cùng một cặp có tương tác bằng 0. Bảng dưới là đơn vị điểm của **tương tác AP**, tổng bốn dòng giữa bằng dòng đầu. Phần còn lại có thể lớn hơn tổng do một số đóng góp âm.

| Thành phần | Thay cả hai miền, CI95 | Chỉ sketch | Chỉ photo |
|---|---:|---:|---:|
| I ban đầu |4,523 [3,178, 5,999]|1,666|2,678|
| Chuẩn hóa CLS |+0,321 [0,172, 0,497]|+0,236|+0,094|
| Mẫu số photo |−0,698 [−2,169, 0,705]|0|−0,198|
| Số hạng chung |+0,285 [−1,556, 1,978]|+0,088|+0,298|
| Thứ hạng và AP sau khi bỏ cả ba |+4,616 [3,242, 6,206]|+1,342|+2,484|
| Kiểm tra riêng, chỉ áp P lên log điểm gốc |4,409 [3,129, 5,882]|1,316|2,510|

Phần còn lại trừ nửa tổng dương ở cả ba điều kiện. Với cả hai miền, chênh là +2,354 [1,399, 3,541]. Hai cách loại tương tác cho kết quả khác nhau 0,207 điểm, nên không gán một tỷ lệ nhân quả tuyệt đối. Đoạn này phụ thuộc tham số hóa log và phép chiếu P. [Kiểm tra chỉ dùng thứ tự](route_xor.md) hỏi ngược lại, bao nhiêu lỗi bắt buộc phải có tương tác ngay khi không chọn thang điểm.

Trên 14.179 sketch × 17.100 photo với mọi bản sao, dùng điểm gốc trước làm tròn trong evaluator. Sai lệch I với evaluator tối đa 0,000083 điểm giữa ba điều kiện. I của log điểm sau P tối đa 7,11 × 10⁻¹⁵, sai khác do lưu CLS float32 tối đa 1,20 × 10⁻⁷. Mẫu số photo có đúng tác động 0 khi chỉ thay sketch. Đối chiếu 6.767 bài toán bình phương tối thiểu, 404 thứ hạng có cả đồng điểm và 608 cặp với công thức log trực tiếp. CI thăm dò từ 5.000 lượt bootstrap theo 25 lớp seed 42. Chỉ dùng ảnh RGB gốc đã qua tiền xử lý chuẩn CLIP. Không dùng các bảng phản thực để báo phương pháp.
