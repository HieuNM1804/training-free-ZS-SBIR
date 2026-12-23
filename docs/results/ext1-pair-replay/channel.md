# Kênh nào mang tín hiệu phân lớp của moment?

[Thiết kế](channel-plan.md) · [Kiểm tra độ cong](channel-curvature.md) · [GPU](../../../experiments/ext1_pair_replay/channel.py) · [CPU](../../../experiments/ext1_pair_replay/channel_report.py) · [Số liệu](channel.npz) · [Kết quả](channel.txt)

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Tesla T4. Nhánh `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Khôi phục [theo bản kê](../ext1-visual-error-audit/restore.md) thành công, cả sáu tensor khớp SHA-256 phiên trước. Sai lệch tối đa của đường chéo tái tạo là 5,96 × 10⁻⁸. SHA-256 tệp channel.npz là `1041c36c9807fc1f33c5765ef64e7fdd75ddae213fc19b8c274c05b555f0f130`.

Đổi mức kênh và tương quan chuẩn hóa theo [phân rã đã khóa](channel-plan.md). 00 lấy cả hai từ tổng thông điệp, 11 lấy cả hai từ moment, 01 chỉ thay tương quan của 00 bằng tương quan của 11, 10 chỉ thay mức kênh. Photo cố định. Tỷ lệ thắng trực tiếp là trung bình hai so sánh với hai photo sai lớp kẹp sát một photo đúng lớp khác nguồn. Tính trung bình trong truy vấn trước, bootstrap ghép cặp 25 lớp 5.000 lần, seed 42. Tập ghép phụ thuộc trục và dung sai. Có 9.695.866 cặp đúng lớp khác nguồn trước ghép.

| Trục ghép | Dung sai | Truy vấn | Cặp giữ lại | 01 (%) | 10 (%) | 11 (%) | 01 trừ 11, điểm % [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cosine toàn ảnh |0,001|14.175|45,92%|61,00|50,31|60,27|+0,72 [−0,31, 1,79]|
| Cosine toàn ảnh |0,0001|14.054|23,75%|59,16|48,65|57,93|+1,23 [0,25, 2,22]|
| 11 |0,001|14.173|46,00%|55,01|52,60|50,00|+5,01 [0,66, 9,31]|
| 11 |0,0001|14.088|28,62%|57,75|54,80|50,00|+7,75 [3,95, 11,31]|

**Quyết định.** Loại cả hai ô chéo ở bước chẩn đoán. Với ghép cosine, 01 trừ 11 ở phép nội suy là +1,143 [0,066, 2,251] và +1,857 [0,817, 2,905] điểm phần trăm. Kiểm tra thứ tự trực tiếp ở 0,001 có khoảng chứa 0. Phép nội suy nhạy với độ cong như đã dự đoán. Ngay cả 00 khi ghép bằng cosine trước bình phương cũng chỉ thắng nội suy 14,90% hoặc 31,05%, trong khi so trực tiếp đạt gần 50%. Chi tiết số cặp có đầu trái âm nằm trong [bản in](channel.txt). Không đổi dung sai, không bỏ kiểm tra thứ tự. Ô 10 thua 11 rõ ràng khi ghép cosine.

**Nhận đúng nguồn.** 00, 01, 10 và 11 đạt lần lượt 69,68%, 69,18%, 68,60% và 68,00% khi ghép hai sketch với hai photo cùng lớp. 01 trừ 11 là +1,176 [0,949, 1,412] điểm phần trăm, 10 trừ 11 là +0,602 [0,230, 0,987]. Các số này là tỷ lệ gán đúng. Không chấm mAP cho hai ô chéo.

**Diễn giải.** Khi đã ghép theo cosine, thay tương quan trong khi giữ mức kênh toàn ảnh vẫn phân biệt được photo cùng lớp khác nguồn. Chỉ thay mức kênh thì chưa thấy hiệu ứng tương tự. Tương quan ở đây là tích vô hướng chuẩn hóa chưa trừ trung bình của 49 thông điệp. Kết quả chưa định danh texture, nền hay hình dạng. Cũng chưa chứng minh có lợi thế AP vì các cặp được ghép chỉ là một phần các cặp quyết định AP, không có trọng số theo thứ hạng.
