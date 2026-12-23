# Một mức dễ gây nhầm cho mỗi photo có đủ không?

**Chỉ số cố định theo photo bỏ lỡ sự thay đổi theo truy vấn.** Khi so hai photo cùng lớp, gần nhau về độ dài vector và lượng cạnh, trung bình theo lớp có **89,25%** cặp đảo thứ tự gây lỗi ít nhất một lần giữa 24 lớp truy vấn còn lại. Khi có trọng số độ lớn lỗi, kể cả biết toàn bộ lỗi của tập đo, thứ tự bất biến với truy vấn đạt tối đa **0,770** trên thước đo đồng thuận đã chọn. Một đối chứng có nhãn sử dụng lỗi của cùng lớp truy vấn ở nửa nguồn khác đạt **0,975**. Đây là số đo về chi phí của ảnh sai, không phải mAP, độ chính xác phân lớp hay cận cho phương pháp dùng embedding của truy vấn.

## 1. Dự đoán từ một photo

[Querybank Normalisation](https://arxiv.org/abs/2112.12777) và [Dual Bank Sinkhorn](https://arxiv.org/abs/2508.02538) dùng các tập tham chiếu để giảm hiện tượng một số ảnh hay xuất hiện ở đầu bảng. [NeighborRetr](https://arxiv.org/abs/2503.10526) can thiệp lúc học. Chúng tôi kiểm tra hai lời giải thích ở mô hình đóng băng, không dùng tập tham chiếu trong đặc trưng của ảnh. [Cách quy lỗi](burden.md) dùng nhãn sau khi đã có điểm.

- **Phương sai.** Nếu đầu vào bảng chiếu B sau value có hiệp phương sai đơn vị, mức biến thiên của tích vô hướng theo photo đơn vị g là $\|Bg\|^2$. Kiểm tra cả bản chỉ dùng đường chéo $B^\top B$. Hai phép tính độc lập trên hai T4 lệch tối đa $6,94\times10^{-17}$. [Kế hoạch và giả thuyết](response-protocol.md).
- **Hướng cố định.** Theo động cơ của [Calibrate Before Use](https://arxiv.org/abs/2102.09690), khởi tạo duy nhất từ class embedding và 49 vị trí trong checkpoint, bỏ mọi thông tin pixel. Tính hướng b một lần với đầu đọc cũ rồi đo $g^\top b$. Không tạo ảnh trắng hoặc TTA. Hai GPU cho cùng vector b. Đó là một phép đo tham chiếu trên trọng số, không phải trung bình thực của phân bố sketch. [Kế hoạch và kiểm tra](content-free-protocol.md).

Ghép các hàng cùng lớp bằng lưới thập phân vị của chuẩn vector và tổng sai phân pixel. Có 62.261 cặp, bao phủ 17.060/17.100 photo. 40 hàng không có đối tác trong cùng ô chỉ thiếu ở phép so cặp, vẫn giữ khi tính các chi phí và mAP. Hạng phần trăm giữa hai photo trong một cặp lệch trung bình lần lượt 3,35 và 3,36 điểm phần trăm. Các cặp hòa đóng góp 0 vào hệ số thứ tự. Chênh lệch chi phí giữa hai ảnh cùng chiều với chênh lệch chỉ số đóng góp +1, khác chiều đóng góp −1. Trung bình trong từng lớp photo rồi giữa 25 lớp.

| Chỉ số từ một photo | Đồng thuận với chi phí khi ảnh sai $T_N$ | Với chi phí bỏ sót ảnh đúng $T_P$ | Tổng hai hệ số |
|---|---:|---:|---:|
| Phương sai đầy đủ | +0,069 [0,012, 0,129] | +0,089 [0,031, 0,139] | +0,159 [0,087, 0,228] |
| Chỉ đường chéo | +0,049 [−0,001, 0,101] | +0,102 [0,044, 0,156] | +0,152 [0,082, 0,216] |
| Hướng cố định | +0,068 [0,008, 0,126] | −0,064 [−0,114, −0,014] | +0,004 [−0,057, +0,064] |

Các khoảng đồng thời 95% dùng 50.000 bootstrap theo lớp photo, seed 42, điều chỉnh riêng cho hai nhóm sáu kiểm tra đã định trước. Mỗi chỉ số đều trượt ngưỡng $T_N\ge0,10$ ở nhóm ghép chính. Giá trị 0,069 tương đương tỷ lệ thắng khoảng 53,46% nếu chia đôi trường hợp hòa. Tổng hai hệ số chỉ là kiểm tra chiều, không quy thành điểm AP.

Với hướng b, $T_N$ sau khi ghép thêm theo phương sai là 0,067 [0,011, 0,125] trên 56.190 cặp. Hướng b có cosine 0,098 [0,051, 0,135] với hướng trung bình của các lớp sketch khác. Tuy nhiên, tỷ phần dọc b trong lỗi trừ tỷ phần trong biên phân lớp là −0,0033 [−0,0236, +0,0150]. Không đủ bằng chứng loại hướng này. Tín hiệu dương với chi phí sai xuất hiện cùng lợi ích ở ảnh đúng.

[Bảng theo cách ghép](response.csv) · [Độ phủ](response-coverage.csv) · [Theo lớp](response-classes.csv) · [Đối chứng b](content-free-tests.csv) · [Hai nửa](content-free-means.csv) · [Độ nhạy](content-free-pairs.csv).

## 2. Giới hạn của một thứ tự chung

Với cặp photo e và lớp truy vấn c khác lớp photo, gọi $d_{ec}$ là chi phí ảnh đầu trừ ảnh sau. Một thứ tự chung phải cho đúng một dấu $s_e$ cho mọi c. Nó không thể cùng lúc thỏa hai yêu cầu trái ngược nếu đổi lớp truy vấn. Cận theo [bất đẳng thức tam giác](order-bound-protocol.md) là

$$
\frac{\sum_e s_e\sum_c d_{ec}}{\sum_{e,c}|d_{ec}|}
\le \frac{\sum_e |\sum_c d_{ec}|}{\sum_{e,c}|d_{ec}|}=U.
$$

Cận có trọng số đạt được bằng cách sắp theo tổng chi phí thật của từng photo trong chính nửa đo. Đối chứng theo dấu thay d bằng dấu d, chia cho số cặp nhân 24. Cận này có thể không đạt được do thứ tự đa số không bắc cầu. Không dùng nhãn hoặc cận này để lập bảng xếp hạng truy hồi.

| Cách tính đồng thuận | Cận U của một thứ tự | Tổng 24 lớp ở nửa khác | Chỉ 23 lớp khác ở nửa khác | Cùng lớp truy vấn ở nửa khác | Vượt U [95%] |
|---|---:|---:|---:|---:|---:|
| Theo độ lớn chênh lệch chi phí | 0,770 | 0,767 | 0,660 | 0,975 | +0,205 [+0,173, +0,238] |
| Theo dấu | 0,561 | 0,496 | 0,472 | 0,763 | +0,201 [+0,168, +0,235] |

Dùng cùng 25 lớp photo, hoán đổi hai nửa nguồn. Các lớp và gallery không thay đổi giữa hai nửa. 95% đồng thời cho sáu phép thử trên 50.000 bootstrap cụm lớp photo. Khi bỏ hẳn điều kiện ghép hai đặc điểm, xét đủ 5.925.598 cặp cùng lớp, tỷ lệ đổi dấu là 85,72%. Cận có trọng số là 0,809, đối chứng cùng lớp ở nửa khác đạt 0,978. Do nhãn và cùng gallery, đối chứng chỉ cho biết mức lặp lại có điều kiện, không thể dùng khi triển khai.

Phép chẩn đoán không bác bỏ mọi biểu diễn độc lập từng ảnh. Một vector của photo vẫn có thể thay đổi mức khớp theo hướng của từng sketch. Nó bác bỏ giả định mạnh hơn rằng có một thứ tự cố định nắm được đầy đủ photo nào dễ gây nhầm hơn. [Thử nghiệm thứ 15](correspondence-results.md) kiểm tra một cách biểu diễn theo từng tọa độ, không tạo mức phạt cho toàn ảnh.

[Cận theo cách ghép](order-bound.csv) · [Hiệu giữa các đối chứng](order-contrasts.csv) · [Mã tính cận](../../../experiments/ext1_visual_error_audit/order_bound.py) · [Tái lập](reproduce-correspondence.md)
