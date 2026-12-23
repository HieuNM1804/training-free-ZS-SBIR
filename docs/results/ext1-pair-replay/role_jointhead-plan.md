# Kỳ vọng tích ngoài khi các head cùng đọc một tập vị trí

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · ViT‑B/32, Kaggle Tesla T4, Sketchy Ext‑1 phát triển. [MVP bỏ tương quan](role_headproduct.md) giảm đồng thời mAP và phân biệt nguồn. [Phần chung](role_mixed.md) có ích chủ yếu khi kết hợp với thay đổi cục bộ. Chưa có cơ sở quy lỗi cho nền, màu hay một head cụ thể.

**Vấn đề.** Với $a_{hi}$ là phân phối fixed-prefix của head h, $v_{hi}$ là value đã chiếu tuyến tính và $m_i=\sum_h a_{hi}v_{hi}$, R tỉ lệ với $\mathbb E_{i\sim p}[(m_i/p_i)(m_i/p_i)^\top]$, $p_i\propto\|m_i\|$. Biến ngẫu nhiên này có trung bình đúng. Nhưng ngay cả khi từng head có value hằng theo vị trí thì tỉ số $a_{hi}/p_i$ vẫn có thể làm phương sai khác 0. Đó là biến thiên do quy tắc gộp khi các head có attention khác nhau. Đo mức biến thiên này khi cố định p của ảnh và thay từng value bằng trung bình theo chính attention của head đó, so với biến thiên đầy đủ trước căn. Không suy ra biến thiên luôn có hại.

**Giả thuyết.** Đọc đúng một địa chỉ cho mỗi head theo đúng phân phối riêng, dùng chung một biến ưu tiên liên tục cho mỗi vị trí giữa các head. Lúc ấy value hằng không tạo phương sai và những head có cùng attention luôn chọn cùng vị trí. Tích phân hóa đúng ở tầng đặc trưng, không có lấy mẫu hoặc ảnh bổ sung khi chạy.

$$E_i\sim{\rm Exp}(1),\qquad I_h=\arg\min_i E_i/a_{hi}.$$
$$F(x)=\mathbb E[YY^\top],\qquad Y=\sum_h v_{hI_h}.$$

Đối chứng độc lập thay $E_i$ bằng $E_{hi}$ và giữ mọi biên. Dùng cùng phép căn có dấu, chuẩn Frobenius, một tích vô hướng. Một cặp head A,B có $r_i=A_i/B_i$, $D(t)=\sum_l\max(A_l,tB_l)$. Khi i=j xác suất bằng $A_i/D(r_i)$. Khi $r_i>r_j$ xác suất bằng $A_iB_j\int_{r_j}^{r_i}D(t)^{-2}dt$, còn lại bằng 0. Trên đoạn [a,b] giữa hai nút liền kề, tích phân là $(b-a)/(D(a)D(b))$. Dùng toàn bộ 49 vị trí và 12 head, không tham số. Kiểm tra hai biên, đối xứng, trường hợp trùng phân phối, hoán vị và đối chiếu trên dữ liệu đồ chơi.

Kế thừa [Gandelsman et al., ICLR 2024](https://arxiv.org/abs/2310.05916) cho phép chiếu theo head, [Lin et al., ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) cho chuẩn hóa tích ngoài và [Lorberbom et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/e143c01e314f7b950daca31188cb5d0f-Paper.pdf) cho Gumbel-max dùng chung biến. Ở đây thử moment của đầu ra attention với đủ các cặp vị trí khác nhau. Không nhận tính mới cho Gumbel-max hoặc công thức xác suất.

Dùng duy nhất đặc trưng của mỗi ảnh RGB. Không thống kê ảnh khác khi trích xuất, không ảnh seen, giữ trùng. So với R cùng cache đã xác minh và đối chứng độc lập. 25 cụm lớp truy vấn, 5.000 bootstrap ghép seed 42. Điều kiện giữ gồm mAP@all ≥71,39, hơn R và hơn đối chứng qua CI95, tăng ≥1,5 so R để có ý nghĩa thực tế, không suy giảm rõ rệt ở mAP@200 hay thắng 99 nguồn cùng lớp. Nếu không đạt, loại ngay, không thêm nhánh hay chọn lại tham số.
