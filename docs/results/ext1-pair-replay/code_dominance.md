# Một tên chi phối cả bốn tích ở gần nửa số cặp

Ext‑1 phát triển · 18/12/2026 · research/distinct-latent-events tại e04f01ef · Tesla T4. [Thiết kế](code_dominance-plan.md) · [GPU](../../../experiments/ext1_pair_replay/code_dominance.py) · [Dữ liệu](code_dominance.npz) · [CPU](../../../experiments/ext1_pair_replay/code_dominance_report.py) · [Bảng](code_dominance.txt)

Câu hỏi là tại sao [ghép đúng hai sketch với hai ảnh nguồn](code_inverse.md) giảm từ 71,319% ở CLS xuống 61,918% ở log của tích z. Kiểm tra trên tất cả cặp nguồn khác nhau cùng lớp, mọi cặp bản vẽ tương ứng, mỗi cặp nguồn có trọng số như nhau. Không dùng cặp sketch để sinh đặc trưng.

Với $K(q,g)=z_q^\top z_g$, gọi a là tọa độ có tích lớn nhất và $\rho(q,g)=z_q(a)z_g(a)/K(q,g)$. Nếu a giống nhau trên cả bốn tích thì biên ghép log K bằng chính xác biên ghép của $-\log\rho$. Phần do tích của riêng a triệt tiêu. Kiểm tra đồng nhất thức cho sai số tối đa 3,56 × 10⁻¹⁵. Đây là hệ quả đại số. Nó không bảo đảm rằng mọi trường hợp có một tên lớn đều sai vì phần còn lại vẫn có thể mang bằng chứng.

| Bốn tích | Trọng số | Ghép CLS | Ghép covariance theo μ | Ghép log K | Đóng góp vào chênh CLS trừ log K |
|---|---:|---:|---:|---:|---:|
| Khác tên đầu ít nhất một lần |40,84%|75,28%|73,38%|67,55%|3,155 điểm|
| Cùng tên đầu, chưa quá nửa ở cả bốn |11,47%|69,48%|67,27%|61,68%|0,896 điểm|
| Cùng tên đầu, quá nửa ở cả bốn |47,68%|68,37%|67,13%|57,15%|5,350 điểm|
| Tổng |100%|71,32%|69,70%|61,92%|9,401 điểm|

Hai nhóm cùng tên đóng góp 6,245 [4,470, 8,188] trong 9,401 điểm. Phần vượt nửa là 1,545 [0,313, 2,860]. Giữ trọng số chung theo tích tỷ lệ hai nhóm trong từng lớp, mức giảm ở nhóm cùng tên nhiều hơn 2,236 [0,268, 4,299] điểm. Đây là phân nhóm theo chính đầu ra z, cần tránh diễn giải nhân quả từ liên hệ này.

## Hình học của việc ghép

Bỏ các hằng chỉ theo từng ảnh, log điểm có dạng $F(L_q+L_g)$ với $F(x)=\log\sum_w\mu_w e^{x_w}$. Khi xét hệ số bậc hai của biên quanh 0, các phần hằng, tuyến tính và riêng từng ảnh triệt tiêu, còn $\mathrm{Cov}_\mu(L_q-L_r,L_i-L_j)$. Thực nghiệm tính trực tiếp covariance trên log z đã bỏ prior, không quét nhiệt độ. Theo phân bố μ cố định, xác suất ghép đúng cao hơn log K **7,780** [5,751, 9,750] điểm phần trăm. Trong nhóm cùng tên đầu có tỷ lệ trên nửa ở cả bốn tích, chênh 9,981 [7,217, 12,633]. Với phân bố đều, ghép đúng 67,400% toàn tập.

Đây là bằng chứng rằng cách tổng hợp các từ làm thay đổi tín hiệu phân biệt nguồn có sẵn trong cùng các tọa độ text. Covariance trong bảng là đối chứng chẩn đoán, chưa phải phương pháp đạt mAP lớp tốt. Các CI ghép 25 lớp, 5.000 lần seed 42, giữ nguyên gallery.
