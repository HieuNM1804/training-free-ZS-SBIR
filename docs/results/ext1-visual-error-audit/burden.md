# Một số photo thường đứng cao, một số thường bị bỏ sót

**Kết quả cần giữ.** Với fixed-prefix zero-data trên Sketchy Ext‑1, chọn 10% photo sai trong mỗi lớp theo chi phí với một lớp truy vấn cụ thể ở nửa nguồn A. Những ảnh ấy chiếm **35,64% [33,56, 37,61]** tổng chi phí sai trên nửa B sau khi đổi chiều và lấy trung bình. Nếu chọn theo mức thường xuyên gây nhầm cho các lớp khác, tỷ phần còn 25,99% [24,04, 27,88]. Chênh lệch +9,66 điểm phần trăm [8,38, 11,14]. Đây là kiểm tra xem lỗi có lặp lại. Danh sách ảnh lấy từ A không tham gia truy hồi trên B.

## Tính hai vế của cùng một khoản mất AP

Với truy vấn có P photo đúng, ảnh đúng thứ j có hạng $r_j$. Đánh dấu mỗi cặp đảo gồm photo sai đứng trước ảnh đúng này với chi phí $1/(Pr_j)$. Gán chi phí cho photo sai hoặc cho photo đúng theo [hai cách độc lập](burden-protocol.md). Mỗi vế cộng lại bằng $1-\mathrm{AP}$. Không cộng hai vế. Hạng dùng thang điểm của evaluator. Mỗi hàng gallery giữ nguyên một lần theo chỉ số, kể cả khi nội dung trùng lặp.

Dùng hai nửa nguồn theo [giao thức tách nguồn](disjoint.md). Mỗi lớp có 50 nguồn mỗi nửa, lấy trung bình các bản vẽ của cùng nguồn trước khi cộng chi phí cho các lớp. Mỗi nguồn có trọng số bằng nhau. Cố định nhóm 10% theo AP của nửa còn lại và dùng chính các hàng đó cho cả hai cột dưới. Kiểm tra chính dùng đủ 17.100 ảnh, 14.179 truy vấn. Nếu nhiều ảnh cùng chi phí ở ngưỡng 10%, chia đều phần khối lượng còn thiếu chỉ khi tính thống kê.

| Nhóm 10% xác định từ nguồn khác | Tỷ phần chi phí mất AP | Tỷ phần số cặp đảo | Tỷ số hai tỷ phần [95%] |
|---|---:|---:|---:|
| Ảnh đúng khó tìm cho lớp của nó | 18,23% | 25,08% | 0,727 [0,616, 0,868] |
| Ảnh sai gây nhầm đúng cặp lớp | **35,64%** | 20,98% | **1,699 [1,614, 1,770]** |
| Ảnh sai hay gây nhầm cho nhiều lớp khác | 25,99% | 17,63% | 1,474 [1,412, 1,526] |

Số cặp đảo dùng mẫu số $P(17100-P)$ ở mỗi truy vấn. Chi phí AP tính trọng số lớn hơn cho các cặp có photo đúng ở hạng cao. Do đó các photo sai của đúng cặp lớp có tỷ phần chi phí lớn hơn tỷ phần số cặp, còn các photo đúng thường tụt xuống cuối có xu hướng ngược lại. Chuyển tiêu chí chọn nhóm ở A từ chi phí AP sang số cặp đảo cho các tỷ phần AP lần lượt 17,36%, 35,42%, 25,95%. Khi chỉ tính thống kê chi phí ở 14.600 photo ngoài các ID nguồn nhưng giữ nguyên danh sách xếp hạng, ba số tương ứng theo tiêu chí AP là 18,25%, 35,66%, 25,84%.

**Hai loại ảnh khó không trùng nhau một cách hệ thống.** Nếu chọn 10% photo khó tìm nhất đối với chính lớp của chúng ở A, các hàng đó chịu 8,96% [8,12, 9,78] chi phí sai ở B. Ngược lại, nhóm 10% thường gây nhầm cho các lớp khác chịu 10,20% [9,50, 10,97] chi phí khi phải được nhận đúng. Đây là kiểm tra chéo về **chi phí**. Không suy ra hai danh sách photo hoàn toàn tách biệt. Xem [kế hoạch kiểm tra bổ sung](burden-overlap-protocol.md).

## Nhận biết độ khó từ một ảnh

Đặt $t_{hi}=v_{hi}B_h$ là thông điệp ở ô i, head h qua đường truyền tuyến tính cuối. Đặt $z=\sum_{hi} a_{hi}t_{hi}$. Kiểm tra hai tín hiệu độc lập của ảnh, độ dài $\|z\|$ và độ đồng thuận $\|z\|/\sqrt{12\sum_{hi}a_{hi}\|t_{hi}\|^2}$. Mẫu số thứ hai là RMS của đóng góp khi chọn đều một head và chọn ô theo attention của head đó, có tính đúng hệ số 12. Độ đồng thuận nằm trong [0,1] theo Jensen. Không sử dụng ngưỡng thập phân vị khi tạo embedding.

| 10% thấp nhất trong từng lớp photo | Chi phí khi là ảnh đúng [khoảng đồng thời] | Chi phí khi là ảnh sai [khoảng đồng thời] |
|---|---:|---:|
| Độ dài trước chuẩn hóa | 13,03% [11,97, 14,51] | 15,74% [13,58, 17,71] |
| Độ đồng thuận | 13,52% [12,45, 15,05] | 11,84% [10,49, 13,06] |

Cả bốn cận dưới đều vượt tỷ lệ chọn đều 10%. Photo có độ dài thấp xuất hiện nhiều hơn kỳ vọng ở cả hai loại chi phí. Hạ điểm hàng loạt mọi photo như vậy có thể làm xấu trường hợp cần nhận ra ảnh đúng. Bảng [mười nhóm theo độ dài và độ đồng thuận](burden-deciles.csv) cho thấy mức chi phí sai giảm từ 15,74% ở nhóm chuẩn nhỏ nhất xuống 6,20% ở nhóm chuẩn lớn nhất. [Thử nghiệm trung bình hướng](angular-results.md) kiểm tra một giả thuyết cụ thể về độ phân tán phía sau tín hiệu này.

## Quan hệ với tài liệu

[QB-Norm](https://arxiv.org/abs/2112.12777) dùng tập truy vấn tham chiếu để hiệu chỉnh hiện tượng một số ứng viên thường xuyên đứng đầu. [NeighborRetr](https://arxiv.org/abs/2503.10526) phân biệt các láng giềng hữu ích và bất lợi trong khi học. [vMF-CLIP](https://arxiv.org/abs/2612.15175) và [Magnitude-Aware CLIP](https://arxiv.org/abs/2511.09948) là các tiền lệ về chuẩn vector. Ở đây dùng chuẩn của đường đọc 49 patch, không dùng trọng số học thêm và không đưa bảng tần suất gallery vào thuật toán. Đóng góp chẩn đoán là hai cách gán chính xác cùng một mất mát theo AP, kèm đối chứng thay nguồn, thay lớp và thay tiêu chí. Chưa có căn cứ để tuyên bố mới về mặt thuật toán.

Khoảng mô tả 95% lấy 5.000 mẫu bootstrap theo 25 lớp truy vấn, seed 42, gallery và phép chia nguồn cố định. Bốn khoảng đồng thời cho độ dài và độ đồng thuận dùng Bonferroni trên 50.000 mẫu. Kết luận có điều kiện trên các ảnh và 25 lớp cùng tập phát triển. Không nhân rộng 600 cặp lớp thành các mẫu độc lập.

[Chi phí theo ảnh](burden.csv) · [Đối chiếu chéo](burden-cross.csv) · [Mã chạy](../../../experiments/ext1_visual_error_audit/burden.py) · [Kiểm tra CPU](../../../experiments/ext1_visual_error_audit/burden_report.py) · [Đo chồng lấn](../../../experiments/ext1_visual_error_audit/burden_overlap.py) · [Tệp gốc](results/burden-cost.json) · [Độ dài và đồng thuận](results/burden-quality.json)
