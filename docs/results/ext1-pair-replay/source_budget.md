# Sửa hoàn hảo một ảnh nguồn chỉ thu hồi 0,053 điểm mAP

18/12/2026 · Ext‑1 phát triển · research/source-ap-bound tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. [Kế hoạch](source_budget-plan.md) · [GPU](../../../experiments/ext1_pair_replay/source_budget.py) · [Dữ liệu](source_budget.npz) · [CPU](../../../experiments/ext1_pair_replay/source_budget_report.py) · [Kiểm chứng](source_budget.txt)

Trên 14.179 sketch và 17.100 photo, mỗi truy vấn có **378 đến 800 ảnh đúng lớp**. Nhiều ảnh đúng có thể đứng trước ảnh nguồn mà AP vẫn đạt 100%. Chỉ thay đổi thứ tự giữa các ảnh cùng lớp đúng giữ nguyên chuỗi đúng sai và do đó giữ nguyên AP. Để thấy giá trị của việc nhận đúng nguồn ngay cả khi vài ảnh sai đang đứng trước, ta giả sử biết nguồn và đưa riêng ảnh đó lên hạng nhất. Thứ tự 17.099 photo còn lại được giữ nguyên.

## Kết quả với z

Tất cả phép đo dưới đây là giả định dùng nhãn **sau khi chấm**, tách khỏi [mô hình 78,013773 mAP](refine_measure.md). Mỗi phép đo đều bắt đầu từ cùng danh sách có đủ bản sao. Không có thao tác đổi thứ hạng khi suy luận.

| Giả định biết đáp án | Δ mAP theo lớp | CI95 |
|---|---:|---:|
| Đưa ảnh nguồn lên đầu |+0,05255|[0,04194, 0,06557]|
| Đưa một ảnh đúng chọn đều lên đầu, kỳ vọng chính xác |+0,05858|[0,04643, 0,07310]|
| Đưa ảnh đúng có lợi nhất lên đầu |+0,15474|[0,14072, 0,16999]|
| Đưa ảnh sai có hại nhất xuống cuối |+0,12853|[0,11345, 0,14397]|

Với 50,16% truy vấn, riêng thao tác trên ảnh nguồn không đổi AP. Ở những truy vấn đó không có photo sai nào đứng trước nguồn. Mức tăng từ chọn đều ảnh đúng còn lớn hơn từ chọn nguồn 0,00602 [0,00263, 0,01029] điểm. Ảnh nguồn thường đã được xếp cao.

## Giới hạn độc lập với mô hình

Gọi $r_i$ là hạng của ảnh đúng thứ i trong N ảnh, m là số đúng lớp. Với cách tính [AP chuẩn ở các vị trí đúng](https://openaccess.thecvf.com/content_ICCV_2019/papers/Revaud_Learning_With_Average_Precision_Training_Image_Retrieval_With_a_Listwise_ICCV_2019_paper.pdf#page=3), khi di chuyển ảnh đúng thứ k lên đầu,

$$
AP=\frac{1}{m}\sum_{i=1}^m\frac{i}{r_i},\qquad
m\Delta_k=1-\frac{k}{r_k}+\sum_{i<k}\frac{r_i-i}{r_i(r_i+1)}.
$$

Các ảnh đúng i đứng trước k lùi một vị trí và có thêm một ảnh đúng ở phía trước. Các ảnh sau k không đổi. Đưa ảnh đúng cuối cùng lên đầu luôn có lợi ít nhất bằng mọi lựa chọn khác vì sau phép chuyển, các hạng đúng còn lại là $r_1+1,\ldots,r_{m-1}+1$, nhỏ nhất đồng thời. Mỗi hạng nguyên $r\ge i$ thỏa

$$
\frac{r-i}{r(r+1)}\leq \frac{1}{4i+2},
\quad\text{vì}\quad (r-2i)(r-2i-1)\geq0.
$$

Dùng $r_m\le N$ cho ta trần chặt trên mọi danh sách khi $N\ge2m$, đạt đồng thời với $r_i=2i$ cho $i<m$ và $r_m=N$.

$$
\max\Delta AP=\frac{1}{m}\left(1-\frac{m}{N}+\sum_{i=1}^{m-1}\frac{1}{4i+2}\right).
$$

Trần trung bình có trọng số truy vấn trên Ext‑1 là **0,38423 điểm mAP**, trần riêng từng lớp từ 0,32691 đến 0,64881. Đây là giới hạn toán học cho việc chỉ thay vị trí **một ảnh đúng**. Một thay đổi ở tầng biểu diễn có thể đổi rất nhiều vị trí nên không chịu giới hạn này. Kết quả cũng không áp dụng cho chỉ số truy hồi chỉ có một ảnh đúng trên mỗi truy vấn.

## Tầm thay đổi để lấy thêm 1,5 điểm

Với cùng một hạn mức t cho mọi truy vấn, lựa chọn tốt nhất khi được đưa t ảnh đúng lên đầu là t ảnh đúng cuối cùng. Các hạng đúng là $1,\ldots,t,r_1+t,\ldots,r_{m-t}+t$. Tương tự, đưa t ảnh sai đầu xuống cuối cho hạng đúng $\max(i,r_i-t)$. Điều này tối ưu riêng từng loại di chuyển bằng cách cho từng ảnh đúng hạng nhỏ nhất có thể. Tìm ngưỡng bằng chia đôi cho hai trường hợp.

| Thao tác lý tưởng trên z | Dưới ngưỡng | Vừa qua ngưỡng |
|---|---:|---:|
| Chọn ảnh đúng đưa lên đầu |12 ảnh, +1,4423|13 ảnh, +1,5385|
| Chọn ảnh sai đưa xuống cuối |35 ảnh, +1,4786|36 ảnh, +1,5021|

Các ngưỡng là ước lượng điểm ở đúng thứ hạng của z. CI ở 13 và 36 còn chứa 1,5. Không thể coi các số này là yêu cầu tối thiểu chung cho mọi thay đổi phương pháp. Chúng cũng không phải siêu tham số của mô hình.

## Kiểm chứng

Khớp AP gốc từng truy vấn ở evaluator, giữ cùng phép đổi thang float32 và topk trên CPU. Tính lại AP ở double cho sai số tối đa 1,85 × 10⁻⁷ theo đơn vị 0–1. Hai cách đo di chuyển một ảnh cho sai số dưới 10⁻¹³. Mã CPU còn vét cạn 2.211 danh sách nhị phân có $2\le N\le11$ và $1\le m\le N/2$, xác nhận lựa chọn tốt nhất cùng trần tương ứng. Bootstrap ghép 25 lớp theo trọng số truy vấn, 5.000 lần seed 42, cố định gallery. Tất cả số liệu đều trên Ext‑1 phát triển.
