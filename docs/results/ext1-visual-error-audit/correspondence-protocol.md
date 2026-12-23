# Căn chỉnh giữa attention và value so với mức ngẫu nhiên trong cùng ảnh

Khóa ứng viên thứ 15, một phép chuẩn hóa tại đầu đọc, không tham số tự do. Không thêm nhánh, đổi score, dùng text, dữ liệu seen, gradient, biến thể ảnh hoặc phân bố gallery. Giữ nguyên toàn bộ 14.179 sketch và 17.100 photo gồm các hàng trùng của Sketchy Ext‑1. Chỉ dùng OpenAI CLIP ViT-B/32 và cosine giữa hai vector 512 chiều.

## Vì sao đổi câu hỏi

[Độ nhạy với trọng số và tham số cố định](response-protocol.md) của riêng photo chưa đủ dự báo lỗi. [Kiểm tra thứ tự](order-bound-protocol.md) cho thấy ảnh nào gây lỗi phụ thuộc hướng truy vấn. [Cơ chế chuẩn cột](routed-results.md) đã giả sử các value có phương sai và hướng như nhau. Thay đổi theo ảnh khi đó quá nhỏ. Cả [tỷ trọng phần đọc đều](readout.md) và [các trục khuếch đại](coordinates.md) đều liên hệ với sai số. Cần một phép đo có cùng nghĩa khi một tọa độ mạnh do nội dung ảnh và khi nó mạnh vì cả đầu đọc lẫn mọi vị trí đều mang sẵn tín hiệu đó.

Đề xuất đo mức **vượt ghép ngẫu nhiên của attention và value trong từng tọa độ**. Mỗi ảnh có thể vượt mức nền theo những tọa độ riêng, do đó các ảnh đối tác khác nhau kiểm tra những hướng khác nhau. Giả định có thể sai là thông tin riêng của sketch và photo chủ yếu nằm ở sự đồng biến này. Nếu các trục có độ thay đổi nhỏ chủ yếu là nhiễu, chuẩn hóa sẽ hại nhận dạng.

## Một cơ chế và tiền lệ

[XCiT, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/a655fbe4b8d7439994aa37ddad80de56-Abstract.html) tính tích vô hướng các kênh đã chuẩn hóa dọc theo token. [MCNCC](https://arxiv.org/abs/1804.02367) xét tương quan chuẩn hóa đa kênh để so hai miền. Ở đây xét sự tương ứng **trong một ảnh** giữa các vị trí mà mỗi head chú ý và thông điệp mà nó sẽ đưa ra. Đối chứng NCC là phép tương quan chuẩn hóa trên hai bảng trong cùng ảnh. Không tái lập khối học của XCiT hoặc phép đối sánh giữa hai ảnh có căn chỉnh không gian của MCNCC. [Shiraishi và cộng sự, ICML 2024](https://proceedings.mlr.press/v235/shiraishi24a.html) nghiên cứu kiểm định attention. Phép đo này không tính p-value hay kiểm định chọn lọc.

Với N = 49, $V_{hij}$ là value của patch i tại head h đã chiếu sang trục đầu ra j sau ma trận B. Với từng head, trừ trung bình qua i khỏi attention và V để được $A_{hi}$ và $X_{hij}$. Dùng một hoán vị đồng đều giả định $\pi$ cho các vị trí, giống nhau ở mọi head để giữ quan hệ giữa các head tại cùng vị trí. Trong mô hình tham chiếu này $S_j(\pi)=\sum_{h,i} A_{hi}X_{h,\pi(i),j}$ có kỳ vọng bằng 0. Với hoán vị đồng nhất, ký hiệu $S_j$.

$$
K_{h\ell}=\sum_i A_{hi}A_{\ell i},\qquad G_{h\ell j}=\sum_i X_{hij}X_{\ell ij}\\
\sigma_j^2=\frac{1}{N-1}\sum_{h,\ell}K_{h\ell}G_{h\ell j},\quad S_j=\sum_{h,i} A_{hi}X_{hij}\\
f=\operatorname{Norm}\big((S_j/\sigma_j)_{j=1}^{512}\big).
$$

Công thức phương sai theo lấy mẫu không hoàn lại. Hai vị trí khác nhau có hiệp phương sai bằng đối của hiệp phương sai một vị trí chia cho N−1. Các hàng A có tổng bằng 0. Suy ra công thức trên. Tính trực tiếp từ bảng, không sinh hoán vị cho dữ liệu và không chạy lại backbone. Nếu phương sai bằng 0, phần tử tương ứng đặt bằng 0. Khi cả vector bằng 0, ghi nhận lỗi và loại. Kiểm tra trên ví dụ đại số 5 vị trí bằng cách duyệt 120 hoán vị, kiểm tra bất biến đổi thứ tự đồng thời và hệ số dương theo trục trên ví dụ tổng hợp. Không biến đổi ảnh thật.

## Đối chứng và ngưỡng

- **shared** duy nhất là ứng viên. Dùng cùng quy tắc ở sketch và photo.
- **center** là tử số S đã chuẩn hóa vector, chính là trừ phần đọc đều. **ncc** là tương quan trên hai bảng đã định tâm, chia cho $\|A\|_F\|X_{::j}\|_F$. **separate** thay hoán vị chung bằng hoán vị độc lập từng head, chỉ còn hạng đường chéo trong công thức phương sai. Đó là đối chứng tách vai trò phụ thuộc cùng vị trí. **fixed** giữ nguyên biểu diễn gốc. Không chọn lại đối chứng.
- Báo chi phí, độ tương đồng với các mốc, AP, P@100 và top 10 nguồn. Dùng 5.000 bootstrap theo lớp ghép cặp, seed 42. Chỉ giữ shared nếu đạt 71,39 mAP trở lên với cận dưới dương khi trừ từng đối chứng và mốc lịch sử 69,389. So B1 sau chấm. Dừng nếu trượt, không đổi bên áp dụng, thêm hệ số hay khử thêm chiều để cứu.
