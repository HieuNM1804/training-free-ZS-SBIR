# Trung bình hướng của thông điệp do từng head chọn

## Khóa trước khi xem điểm Ext‑1

[Đối chứng ảnh gây lỗi](burden.csv) cho thấy trong mỗi lớp, nhóm 10% photo có độ đồng thuận thấp của thông điệp patch chịu 13,52% chi phí ở vai trò ảnh đúng và 11,84% ở vai trò ảnh sai. Ảnh có chuẩn nhỏ cũng có hành vi tương tự. Hạ độ tin cậy chung của ảnh có thể trừng phạt cả trường hợp ảnh đúng. Giả thuyết là một số cách kết hợp các vùng làm CLIP thiên về thông điệp có độ dài lớn, dù không phản ánh phần nội dung bền vững của sketch và photo.

Kế thừa diễn giải chọn vùng theo xác suất trong [Show, Attend and Tell](https://arxiv.org/abs/1502.03044), và động cơ mô tả bất định xuyên miền trong [PCME](https://arxiv.org/abs/2101.05068). Ở đây không học phân bố, không lấy mẫu nhiều ảnh hay thay từng tầng. Dùng xác suất 49 patch của chính mỗi head ở đầu đọc cố định, lấy kỳ vọng theo hướng trên mặt cầu ngay trong phép đọc. Xuất một vector cho mỗi ảnh. Không dùng điểm giữa hai phân bố và không đổi hàm cosine.

$$
\begin{aligned}
I_h &\sim \mathrm{Categorical}(a_{h1},\ldots,a_{h49}),\qquad I_h\perp I_k \text{ khi }h\ne k\\
Z &=\sum_{h=1}^{12}v_{hI_h}B_h,\qquad f_0=\operatorname{Norm}(E[Z])\\
f_* &=\operatorname{Norm}\left(E[\operatorname{Norm}(Z)]\right)
     =\arg\max_{\|f\|=1} E[\cos(f,Z)].
\end{aligned}
$$

Ý nghĩa của bước thay thế duy nhất là bỏ độ dài làm trọng số ẩn của mỗi hướng đọc. $E[Z]=E[\|Z\|\operatorname{Norm}(Z)]$. B gồm đúng phép chiếu output, trừ trung bình, gain và projection của fixed-prefix. Cực trị trên là do bất đẳng thức Cauchy–Schwarz. Giả định các head độc lập chỉ là mô hình hóa bất định của đầu đọc, không phải phát hiện chúng độc lập về thống kê. Hướng bằng 0 được đóng góp bằng vector 0, nếu trung bình bằng 0 dùng vector chuẩn và ghi số lần.

## Kế hoạch số học và đối chứng

Một lượt ViT cho mỗi ảnh. Tích phân trên 12 biến rời rạc có 49 lũy thừa 12 kết hợp. Cố định một dãy Sobol trộn seed 42, 4.096 điểm 12 chiều cho mọi đầu vào. Tra hàm phân phối tích lũy từng head. Chỉ tính tích phân tuyến tính và phép chuẩn hóa trên các value sẵn có. Không làm biến dạng ảnh, không dropout, không chạy thêm backbone. Số điểm là độ chính xác số học, không dò theo AP. Kiểm tra trên trường hợp mọi head xác định và khi chỉ một head có hai giá trị với xác suất bằng nhau. Dùng 2.048 điểm đầu làm đối chứng hội tụ, không làm ứng viên thứ hai.

- fixed dùng kỳ vọng tuyến tính chính xác như baseline.
- linear dùng cùng 4.096 điểm, lấy tổng vector rồi chuẩn hóa. Phải có chênh lệch mAP tuyệt đối dưới 0,10 so với fixed để tin cậy tích phân cho phép đối chứng.
- angular là ứng viên duy nhất, dùng trung bình hướng ở cả hai phía. half là đối chứng hội tụ của ứng viên, cũng cần lệch dưới 0,10 mAP.
- sketch và photo chỉ thay một phía. Không đổi vai đối chứng sau khi có điểm. Đo thêm tỷ lệ trúng nguồn trong top 10 để phát hiện đánh đổi.
- Chỉ giữ nếu angular đạt ít nhất 71,39 mAP, thỏa hai kiểm tra số học và cận dưới 95% dương so với fixed, mốc 69,389 lịch sử và linear. Nếu trượt, dừng. Dùng 5.000 lượt bootstrap theo 25 lớp ghép cặp, seed 42. Giữ toàn bộ 14.179 sketch và 17.100 photo Ext‑1, kể cả bản trùng. Mọi thống kê tập ảnh chỉ xuất hiện khi đánh giá.
