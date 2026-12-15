# Ba hướng thay thế độc lập · chỉ Sketchy Ext‑1

**Ưu tiên hướng 1.** [Chẩn đoán](README.md) chỉ ra rằng, với cùng ảnh nguồn và số ô phẳng, mức chênh giữa độ phủ attention và lượng nét có liên hệ mạnh với AP. Chưa thấy lợi ích nhất quán của việc ép vị trí attention khớp từng nét. Hướng 1 tách hai giả thuyết này bằng một phép thử trực tiếp. Hướng 2 kiểm tra trục đặc trưng phụ thuộc độ chi tiết của photo. Hướng 3 kiểm tra tổn thất khi cộng gộp mọi vị trí của ảnh. Mỗi hướng xuất phát độc lập từ cùng mốc zero-data. **Chưa viết hoặc chạy mã phương pháp.**

## Quy ước

CLIP ViT-B/32 đóng băng. Gọi $a_{hi}$ là xác suất attention của query cố định ở head $h$ trên patch $i$, $v_{hi}$ là value tương ứng, $H=12$, $n=49$. $L$ gồm phép chiếu đầu ra, trừ trung bình kênh, nhân hệ số của LN cuối và chiếu thị giác, đều tuyến tính như [bộ đọc gốc](../../../tf_sbir/static_patch_read.py). Đặt $t_i=L((a_{hi}v_{hi})_{h=1}^H)$, $z=\sum_i t_i$, $U(z)=z/\|z\|_2$. Mốc gốc dùng cosine giữa hai vector $U(z)$. Tính $t_i$ chỉ là viết lại phép đọc gốc thành từng hạng.

Mỗi ảnh được trích xuất độc lập đúng một lần. Không cần nhãn, cặp nguồn, từ điển, ảnh seen, dữ liệu hiệu chỉnh hay phân bố gallery. Chỉ dùng nhãn và liên kết nguồn sau xếp hạng để chẩn đoán. Không ghép ba hướng, không thêm nhánh điểm, không lấy top-k để xếp hạng lại. Cả ba có **0 siêu tham số cần chọn**. Các đối chứng chỉ được chấm riêng.

## 1. Giới hạn số ô hiệu dụng của attention theo lượng nét

**Can thiệp ở sketch.** Nếu CLIP trải attention lên quá nhiều vị trí so với thông tin thực có trong bản vẽ, ta giữ thứ tự ưu tiên các vị trí mà CLIP đã chọn và chỉ giảm số ô hiệu dụng tới mức quan sát được ở nét. Cùng số ô hiệu dụng có thể ứng với các vị trí rất khác nhau.

$$
\begin{aligned}
m_i &= H^{-1}\sum_h a_{hi},\quad e_i=g_i/\sum_jg_j,\quad N(p)=1/\|p\|_2^2 \\
K &= \min\{N(m),N(e)\}\\
p^\star &= \arg\min_{p\ge0,\ \mathbf1^\top p=1,\ \|p\|_2^2=1/K}\|p-m\|_2^2\\
f_s &= U\left(\sum_i\frac{p^\star_i}{m_i}t_i\right),\qquad f_p=U(z_p).
\end{aligned}
$$

$g_i$ là tổng biến thiên cường độ ngang và dọc trong ô, đo trực tiếp trên raster hiện có, không biến đổi ảnh đưa vào CLIP. Nếu mọi $g_i=0$, đặt $e$ đều. Phép chiếu tương đương chuẩn hóa phần dương của $m_i-\theta$ trong trường hợp không suy biến. $\theta$ là nghiệm ràng buộc mỗi ảnh. Nếu $m$ đã đủ tập trung thì giữ nguyên. Với cực đại đồng hạng gây nghiệm không duy nhất, ưu tiên nghiệm có tích vô hướng lớn nhất với $e$, sau đó dùng thứ tự ô cố định. Tỷ lệ giữa các head **tại cùng một ô** được bảo toàn trên phần còn lại, tổng của từng head có thể thay đổi. Không tự chuẩn hóa lại từng head. Không cần phân loại head theo hình dạng. Có thể tính nghiệm bằng công thức đóng. Với tập $k>K$ ô có khối lượng lớn nhất, đặt $\theta=\mu_k-\sqrt{K\sigma_k^2/(k-K)}$ theo trung bình và phương sai chia cho $k$ của các khối lượng đó. Chọn tập có $m_{(k)}>\theta\ge m_{(k+1)}$ với $m_{(50)}=0$. Đây là phép tính trên một vector đã sắp thứ tự, không có quá trình học hay tối ưu tham số lúc test.

**Căn cứ và điểm yếu.** Trong 2.225 cặp cùng nguồn có cùng số ô phẳng, $N(m)-N(e)$ cao hơn gắn với −6,38 điểm AP, trong đó −5,43 từ nhóm A. Khoảng cách biến phân toàn phần giữa hai bản đồ chỉ cho −0,23 [−3,07, 2,17]. Giả thuyết này sẽ thất bại nếu các patch ngữ cảnh ít nét chính là nơi CLIP cất thông tin nhận dạng. Đây cũng là lý do không chuyển tất cả trọng số sang một mặt nạ nét.

**Ranh giới đóng góp.** [CLIP-SBIR](https://openaccess.thecvf.com/content/CVPR2023/papers/Sain_CLIP_for_All_Things_Zero-Shot_Sketch-Based_Image_Retrieval_Fine-Grained_or_CVPR_2023_paper.pdf) học prompt theo miền. [ClearCLIP](https://arxiv.org/abs/2407.12442) thay đường truyền đặc trưng cuối và dùng self-self attention. [TraceCLIP](https://arxiv.org/abs/2607.26107) lần theo đóng góp patch vào CLS để hiệu chỉnh liên kết cục bộ. [Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) bỏ cạnh CLS tự chú ý rồi chuẩn hóa lại, nên giữ tỷ lệ giữa các patch. Các cơ chế này chưa đặt ràng buộc số ô hiệu dụng theo bản vẽ.

Phép chiếu độ thưa đã có trong [Thom & Palm](https://www.jmlr.org/papers/v14/thom13a.html). [Sparse Attention for Dense Open-Vocabulary Prediction in CLIP](https://arxiv.org/abs/2607.07135) đã thay softmax bằng entmax. [DIH-CLIP](https://openaccess.thecvf.com/content/ICCV2025/papers/Duan_DIH-CLIP_Unleashing_the_Diversity_of_Multi-Head_Self-Attention_for_Training-Free_Open-Vocabulary_ICCV_2025_paper.pdf) dùng entropy để chọn head. Đóng góp khả dĩ ở đây là bằng chứng rằng **độ tập trung của nét dự báo mức tập trung không gian cần thiết cho phép đọc CLS**, trong khi vị trí do mô hình xác định. Chỉ làm attention thưa hơn sẽ khó đủ mới.

**Chi phí, MVP và bác bỏ.** Tính $g$ trong $O(224^2)$, sắp xếp 49 số và giải theo tập ô hoạt động trong $O(n\log n)$, sau đó nhân lại trọng số trước phép đọc cũ. Dùng nguyên chỉ mục photo 512 chiều zero-data. Chạy đúng một lượt toàn Ext‑1. Nếu vượt ngưỡng chung, đối chứng làm sắc cố định $p_i\propto m_i^2$ vẫn giữ cùng tỷ lệ head. Kiểm tra chênh AP với đối chứng và mức thu hẹp bất lợi của bản có $D$ cao trong các cặp cùng số ô phẳng đã khóa. Nếu không hơn đối chứng hoặc bất lợi không thu hẹp ổn định qua bootstrap, bác bỏ diễn giải về độ phủ.

## 2. Loại một trục phụ thuộc độ chi tiết trong biểu diễn photo

**Can thiệp ở hình học đặc trưng.** Giữ nguyên toàn bộ attention. Từ từng photo, ước lượng hướng mà đầu ra CLIP thay đổi khi các patch nhiều chi tiết được ưu tiên hơn các patch ít chi tiết. Loại thành phần nằm trên đúng hướng đó.

$$
\begin{aligned}
\bar g_h &= \sum_i a_{hi}g_i\\
d_p &= L\left(\left(\sum_i a_{hi}(g_i-\bar g_h)v_{hi}\right)_{h=1}^H\right)\\
P_p &= I-d_pd_p^\top/\|d_p\|_2^2\\
f_p &= U(P_pz_p),\qquad f_s=U(z_s).
\end{aligned}
$$

$g_i$ là tổng biến thiên cường độ trong ô photo. $d_p$ là hiệp phương sai có trọng số giữa độ chi tiết và value, được chiếu sang không gian ảnh. Nếu trục hoặc vector còn lại bằng 0, giữ vector gốc và ghi lại số trường hợp suy biến. Về đại số, nếu thay $a_{hi}$ bởi $a_{hi}[1+\epsilon(g_i-\bar g_h)]$ trong miền trọng số hợp lệ, đầu ra trước chuẩn hóa là $z_p+\epsilon d_p$. Giữ phép chiếu của ảnh ban đầu cố định thì nó triệt tiêu chính xác biến thiên này. Đó là phép kiểm tra lý thuyết, không sinh thêm view, không dùng gradient. Chưa có đảm bảo bất biến với mọi thay đổi texture hoặc vật thể.

**Căn cứ và điểm yếu.** Nhóm B chiếm 8,72 điểm. Khi giữ nguyên cặp ảnh, truy vấn photo xếp đúng còn nhiều bản vẽ cùng nguồn vẫn sai. Trên toàn bộ các cặp sai, photo gây nhiễu có lượng cạnh thấp hơn kỳ vọng tương đối với photo đúng, chênh −0,149 [−0,272, −0,021]. Dấu hiệu này thuộc toàn bộ lỗi, chưa xác nhận nguyên nhân riêng của B. Nếu $d_p$ chứa phần nhận dạng như sọc hoặc đường biên vật thể, phép chiếu sẽ làm mất thông tin quan trọng.

**Ranh giới đóng góp.** CLIP-SBIR và [Modality-Aware Representation Learning](https://openaccess.thecvf.com/content/WACV2024/papers/Lyou_Modality-Aware_Representation_Learning_for_Zero-Shot_Sketch-Based_Image_Retrieval_WACV_2024_paper.pdf) học cơ chế thích nghi hoặc tách miền. ClearCLIP và TraceCLIP thay cách tạo đặc trưng dày. Is CLIP Cross-Eyed? can thiệp vào đường attention của CLS. Ở đây trục bị loại được xác định bằng một biến thiên có thể kiểm chứng ngay trong một photo. Phép chiếu trực giao tự nó là toán học chuẩn.

**Chi phí, MVP và bác bỏ.** Thêm $O(224^2+nH d_h)$ và một lần áp dụng $L$ cho mỗi photo với $d_h=64$. Không lập ma trận chiếu 512 × 512, chỉ cần tích vô hướng. Giữ nguyên kho sketch. Chạy một lần toàn bộ photo và cosine. Nếu vượt ngưỡng chung, đối chứng thay $g_i$ bằng hoán vị cố định seed 42 của 49 giá trị **trong ảnh đó**, chỉ để kiểm tra vai trò của tương ứng vị trí. Bác bỏ nếu không hơn phép chiếu đối chứng hoặc không sửa được các cặp B gốc một cách ổn định. Không tìm trục thứ hai.

## 3. So khớp vùng đóng góp trong hệ tọa độ riêng của từng ảnh

**Thay phép nén toàn ảnh.** Mỗi patch ghi vector $t_i$ vào một ô vuông. Chuẩn hóa tọa độ theo tâm và độ trải của chính attention từng ảnh. Hai ô chỉ tương tác theo diện tích chúng thật sự chồng lên nhau trong hệ tọa độ này. Không cắt, biến dạng hay chạy lại ảnh. Cách này giữ quan hệ trái/phải, trên/dưới.

$$
\begin{aligned}
c_x &=\sum_i m_i x_i,\qquad r_x^2=\sum_i m_i\|x_i-c_x\|^2\\
C_i^x &= (B_i-c_x)/r_x,\qquad F_x(u)=\sum_i t_i^x\mathbf1_{C_i^x}(u)/|C_i^x|\\
K(x,y)&=\sum_{ij}\frac{|C_i^x\cap C_j^y|}{|C_i^x|\,|C_j^y|}\langle t_i^x,t_j^y\rangle\\
S(s,p)&=K(s,p)/\sqrt{K(s,s)K(p,p)} .
\end{aligned}
$$

$B_i$ là ô gốc cạnh 1, $x_i$ là tâm ô và $m_i$ là attention trung bình của ảnh đang xét. Với softmax hữu hạn thì $r_x>0$. Tích phân $\int F_x(u)\,du$ trả lại đúng $z_x$ của baseline. $S$ là cosine giữa hai trường vector. Không thêm cosine toàn cục. Hệ tọa độ chuẩn hóa tịnh tiến và tỷ lệ của lưới biểu diễn, không đảm bảo CLIP bất biến khi thay đổi pixel đầu vào.

**Căn cứ và điểm yếu.** Trong cùng nguồn, bản có tỷ lệ nét gần photo hơn có lợi +2,14 AP. Cặp lạc đà → ngựa xuất hiện ở cả A, B và C. Một chi tiết ở lưng và một chi tiết ở chân có thể bị cộng chung khi nén về một vector. Chưa chứng minh từng cặp này sai do vị trí, và photo khác tư thế có thể làm hướng này thất bại. Chỉ nhắm C sẽ không đủ mức tăng yêu cầu.

**Ranh giới đóng góp.** CLIP-SBIR học prompt. ClearCLIP và TraceCLIP có thể cho đặc trưng patch tốt hơn nhưng không định nghĩa phép so khớp hai trường đóng góp trong hệ tọa độ nội tại. Is CLIP Cross-Eyed? xử lý thiên lệch trung tâm trong một ảnh. [Lin và cộng sự](https://openaccess.thecvf.com/content/CVPR2023/papers/Lin_Zero-Shot_Everything_Sketch-Based_Image_Retrieval_and_in_Explainable_Style_CVPR_2023_paper.pdf) đã học tương ứng cục bộ cho SBIR. [Kernel đối sánh hình học](https://www.sciencedirect.com/science/article/abs/pii/S1077314215001356) cũng đã có tiền lệ. Điểm cần chứng minh ở đây là giữ nguyên tổng đóng góp CLIP, chỉ thay cách so hình học của chúng mà xử lý được sai lệch tỷ lệ.

**Chi phí, MVP và bác bỏ.** Lưu 49 × 512 thay vì 512 số mỗi ảnh. Với FP16, mỗi photo cần 49 KiB vector, cả gallery khoảng 818 MiB cộng tọa độ. Hai lưới 7 × 7 thẳng trục giao nhau có tối đa $13^2=169$ cặp ô giao diện tích dương. Có thể tính trực tiếp từng khối cho cả 242.460.900 cặp sketch–photo, không lọc trước. Chạy một loạt trên gallery đầy đủ. Nếu vượt ngưỡng chung, dùng đối chứng duy nhất giữ nguyên ô gốc $C_i^x=B_i$. Bác bỏ nếu chuẩn hóa tọa độ không tốt hơn lưới gốc hoặc không thu hẹp bất lợi của các bản vẽ lệch tỷ lệ cùng nguồn. Chi phí cao nhất trong ba hướng.

## Quy tắc quyết định sau khi chọn đúng một hướng

1. Khóa công thức trước khi xem kết quả. Chạy một MVP trên 14.179 truy vấn, giữ cả 17.100 photo theo đúng thứ tự và cùng bộ chấm. Không dùng các tập khác để chọn hướng. Không phép nào lấy đặc trưng từ photo nguồn, bản vẽ lại hay nhãn khi suy luận.
2. **Bỏ nếu mAP dưới 71,39** trên Ext‑1. Giữ đúng yêu cầu +2,00 so với 69,39. Mốc tương đương về dữ liệu là 69,15898 nên ngưỡng này đòi khoảng +2,23 điểm khi so cùng điều kiện. Hai mốc phải báo cáo riêng. Mốc 73,50 được cung cấp là trung bình nhiều tập và có nhánh tên, không dùng để suy ra tăng giảm trên Ext‑1.
3. **Bỏ nếu chênh lệch không ổn định.** Bootstrap ghép cặp 5.000 lần theo 25 lớp, seed 42. Dùng cùng lượt lấy mẫu lớp cho phương pháp và từng mốc. Giữ toàn bộ gallery cố định. Cả hai cận phân vị 2,5% của chênh lệch mAP phải lớn hơn 0. Báo cáo thêm khoảng và tỷ lệ bootstrap vượt +2 so với mốc lịch sử, không đánh đồng ổn định dương với chứng minh tăng tối thiểu 2 điểm trong quần thể.
4. Chỉ nếu qua cả hai cửa trên mới chạy đối chứng cơ chế đã chỉ định. Với 1 và 3, cố định cặp bản vẽ từ kết quả gốc, kiểm tra mức thu hẹp bất lợi so với đối chứng. Với 2, cố định các cặp đảo nhóm B và chi phí AP gốc, so tổng chi phí của cặp được sửa với đối chứng. Các lỗi mới vẫn chịu phạt trong mAP toàn tập. Yêu cầu cận dưới 95% dương cho cả chênh mAP với đối chứng và hiệu ứng cơ chế đúng chiều. Không đạt thì loại, không thêm module hay chỉnh trọng số.
5. Vượt ngưỡng mới đủ để tiếp tục nghiên cứu. Ext‑1 đã được dùng để chọn giả thuyết, nên chưa phải bằng chứng độc lập về khả năng tổng quát hay mức đóng góp đủ cho hội nghị. Mục tiêu tổng thể 75 vẫn là mốc dài hạn. Chờ chọn một hướng trước khi triển khai.
