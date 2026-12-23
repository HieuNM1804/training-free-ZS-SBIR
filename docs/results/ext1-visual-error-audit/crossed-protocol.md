# Tách độ phân biệt lớp khỏi sai lệch giữa hai miền

Phân tích sau khi biết mAP của các phép thử 13 và 14. Chưa xem các hiệu hình học này. Chỉ dùng biểu diễn đã chấm trên Sketchy Ext‑1. Không thay thuật toán, không chọn cấu hình mới và không dùng thống kê nhiều ảnh để biểu diễn từng truy vấn. Sử dụng hướng nghiên cứu về [phụ thuộc vào cách đọc](https://arxiv.org/abs/2609.36101), ý tưởng [đo hình học từ các nhóm quan sát độc lập](https://www.diedrichsenlab.org/pubs/Representational_analysis.pdf) và cách [tách nguồn](disjoint.md) của repo. Khoảng cách ở đây là tích chéo Euclid, không chuẩn hóa theo ma trận nhiễu.

## Cùng lớp, hai nửa nguồn khác nhau

Giữ các chỉ số mAP, P@100, top 10 theo đúng toàn bộ gallery gốc. Phân tích riêng hình học trên các ảnh tương ứng, 100 nguồn mỗi lớp chia hai nửa 50 nguồn theo seed 42. Mỗi nguồn một trọng số sau khi lấy trung bình các bản vẽ của nguồn, không chuẩn hóa lại các vector trung bình. Như vậy ảnh cùng nguồn không thể tự nhân với chính nó trong các tích chéo. Photo ngoài danh sách nguồn vẫn được dùng đầy đủ trong truy hồi. Không xóa ảnh trùng.

Với mỗi cặp lớp khác nhau i và j, gọi $s_A$ là trung bình lớp i trừ trung bình lớp j phía sketch ở nửa A. Định nghĩa tương tự cho $s_B,p_A,p_B$ ở sketch và photo. Dùng các đại lượng

$$
S=\tfrac12 s_A^\top s_B,\quad P=\tfrac12 p_A^\top p_B,\quad
D=\tfrac12(s_A-p_A)^\top(s_B-p_B),\\
L=\tfrac14(s_A^\top p_B+p_A^\top s_B)=\tfrac12(S+P-D).
$$

S và P đo độ phân biệt lớp lặp lại trong từng miền. D đo chênh lệch cách tách lớp giữa hai miền. L là biên cùng lớp trừ khác lớp xuyên miền, trung bình hai hướng hoán đổi A, B. Tịnh tiến chung mọi vector một miền không làm đổi các đại lượng này. Với mỗi phép thay biểu diễn, tách $\Delta L$ thành $W=(\Delta S+\Delta P)/2$ và $G=-\Delta D/2$. W dương nếu lớp tách ra trong một hoặc cả hai miền, G dương nếu sai lệch riêng theo lớp thu hẹp. Báo thêm $L/\sqrt{SP}$ sau khi lấy trung bình S, P, L để phân biệt tăng độ dài với tăng độ khớp hướng. Đây là tỷ số ước lượng có thể vượt 1 do nhiễu, không ép cận và không đồng nhất với AP. Báo thêm sai lệch trung tâm chung dựa trên tích chéo của hiệu trung bình hai miền ở hai nửa.

## Bốn so sánh đã có điểm

1. Chuẩn cột tĩnh trừ fixed-prefix, cả hai là vector 512 chiều.
2. Chuẩn cột theo ảnh trừ chuẩn tĩnh, cô lập tác dụng attention.
3. Căn có dấu toàn ảnh trừ tích ngoài toàn ảnh thô, cả hai là ma trận 512 × 512 đã chuẩn hóa Frobenius.
4. Căn có dấu dùng moment ở sketch trừ căn có dấu toàn ảnh hai miền. Descriptor photo phải giống hệt, nên thay đổi P phải bằng 0.

Tất cả vector đơn vị trước khi lấy trung bình. Dùng điểm đã ghi trước, kiểm tra trực tiếp điểm giữa một số ảnh với tích vô hướng đặc trưng và so điểm ảnh nguồn với bản ghi theo từng truy vấn. Các kết quả chỉ có mảng điểm nguồn ở đối chứng chuẩn cột và tích ngoài cùng các mô tả trước đó được đọc lại để kiểm tra.

## Kiểm chứng

Bootstrap 50.000 lượt theo cụm 25 lớp, seed 42, dùng cùng số lần lặp lớp cho toàn bộ ma trận. Cặp lớp có trọng số bằng tích số lần xuất hiện, loại đường chéo. Kiểm tra đồng nhất thức trong từng mẫu. Bốn đối chiếu nhân ba đại lượng W, G, và thay đổi $L/\sqrt{SP}$ là 12 kiểm tra chính với khoảng Bonferroni đồng thời 95%. Báo thêm trung bình khoảng cách bình phương sketch–ảnh nguồn, sai lệch chung, L và mAP. Chỉ dùng cụm từ cải thiện căn chỉnh tương đối khi tỷ số có cận dưới dương. Không suy ra thay đổi AP từ một biên trung bình.
