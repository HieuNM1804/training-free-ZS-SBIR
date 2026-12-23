# Giảm phần đọc đều theo độ chọn lọc của head

## Giả thuyết trước khi chạy

Chỉ dùng OpenAI CLIP ViT-B/32 trên Sketchy Ext‑1. [Phân rã từ điểm gốc](readout-tests.csv) cho thấy phía sketch, phần đọc đều U chiếm 32,31% biên phân lớp nhưng 60,18% biên ở cặp đảo, đồng thời làm giảm biên hướng. Hai kiểm tra vẫn thỏa sau hiệu chỉnh sáu đối chiếu. Với photo, cận đã hiệu chỉnh của độ dư tỷ trọng lỗi chứa 0. Chọn trước khi chạy **một ứng viên chỉ can thiệp sketch**. Giả thuyết là khi một head gần như không chọn vị trí, không nên để giá trị trung bình của 49 patch có cùng độ tin cậy như ở một head có bằng chứng phân biệt vị trí rõ. Xóa hoàn toàn trung bình có thể mất thông tin đối tượng.

## Phần kế thừa và thay đổi

[AttnScale](https://arxiv.org/pdf/2203.05962) tách hệ số đồng đều và phần biến thiên của attention rồi học độ khuếch đại. [DIH-CLIP](https://openaccess.thecvf.com/content/ICCV2025/papers/Duan_DIH-CLIP_Unleashing_the_Diversity_of_Multi-Head_Self-Attention_for_Training-Free_Open-Vocabulary_ICCV_2025_paper.pdf) dùng entropy để chọn một số head cho phân đoạn. Tại đây mỗi head vẫn truyền toàn bộ chênh lệch giữa các vị trí. Dùng độ chọn lọc của chính head trên một ảnh để xác định phần tín hiệu đồng đều còn được giữ. Không đưa hệ số học, ngưỡng top-k hay nhãn vào thuật toán.

$$
\begin{aligned}
u &= \tfrac1{49}\mathbf1,\qquad d_h=a_h-u\\
g_h &= \frac{\|d_h\|^2}{\|a_h\|^2}=1-\frac1{49\|a_h\|^2}\\
r_h &= d_h + g_h u\\
f &= \operatorname{Norm}\left[\sum_h r_h V_h B_h\right].
\end{aligned}
$$

Vì $d_h\perp u$, $g_h$ là tỷ lệ năng lượng của hệ số đọc nằm ngoài hướng hằng. Cũng là nghiệm duy nhất của $\min_b\|ba_h-d_h\|^2$. Nghiệm này chỉ mô tả độ chọn lọc. Dùng nó để thay hệ số của u là giả thuyết cần thử, không phải định lý về nhiễu thị giác. Không tinh chỉnh. Trọng số sau biến đổi có thể âm. Tổng bằng $g_h$, không softmax lần nữa. Với head đều, thông điệp bằng 0. Nếu mọi head đều và vector tổng bằng 0, giữ vector gốc. Không trừ trung tâm gallery. Không đổi cosine.

## Đối chứng và điều kiện loại

- fixed giữ nguyên hai miền.
- centered chỉ dùng $d_h$ ở sketch. Đây là đối chứng xóa toàn bộ phần DC.
- common cho mọi head sketch cùng hệ số trung bình của 12 giá trị $g_h$ của ảnh ấy. Cùng tổng khối lượng, kiểm tra nhu cầu xử lý riêng từng head.
- sketch là ứng viên chính. photo và both là đối chứng miền, không được chọn lại sau khi xem điểm.
- Giữ duy nhất ứng viên đã nêu nếu đạt ít nhất 71,39 mAP và cận 95% ghép cặp theo lớp dương so với fixed và mốc lịch sử 69,389. Muốn quy công cho g riêng theo head cần hơn cả common và centered với cận dưới dương. Muốn khẳng định chỉ sửa sketch có lợi thế cần hơn cả photo và both. Không cứu kết quả bằng đổi nhiệt độ, số mũ, mức trừ hay hòa điểm. Nếu qua điều kiện chính mới kiểm tra lại mức thay đổi biên hướng. Luôn giữ đủ 14.179 truy vấn và 17.100 photo, mọi bản trùng, cùng evaluator, bootstrap 25 lớp 5.000 lần seed 42.
