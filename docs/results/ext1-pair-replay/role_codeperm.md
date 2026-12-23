# Ghép tên tốt hơn có đưa ảnh đúng lên đầu không?

23/12/2026 · `research/source-excluded-kernel` trên `4922e206` · CPU từ bảng Ext‑1 đã lưu, không cập nhật CLIP. Toàn bộ ánh xạ trong báo cáo này dùng nhãn hậu nghiệm. Không có ánh xạ nào được lưu hoặc đề nghị làm phương pháp.

## Tương phản giữa hai miền

[Thiết kế](role_codeperm-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_codeperm_report.py) · [Kết quả](role_codeperm.txt). Dùng Q và G của [phân rã trước](role_codetransfer.md), 2.500 nguồn. Ma trận M có phần tử bằng xác suất ghép tên i với j cùng lớp khác nguồn trừ xác suất khác lớp. C là tổng đường chéo. C* là tổng lớn nhất theo phép gán song ánh. Chỉ cần giữ hợp các tên có mặt hai bên và đủ tên trống để mọi tên có thể ghép với một tên trống nếu từ điển cho phép. Bảng nhân 100, không phải mAP.

| Hệ | C | C* | Phần R khôi phục | ΔC chéo nguồn [95%] |
|---|---:|---:|---:|---:|
| B1 một tên |31,46|37,25|57,64%|5,37 [2,06, 9,59]|
| B1 hai tên |16,76|18,48|48,62%|1,45 [0,75, 2,35]|
| Z một tên |15,83|20,51|53,88%|3,76 [1,80, 5,96]|
| Z hai tên |7,53|10,41|63,95%|2,42 [1,40, 3,62]|

R = √(AB) − C. Có sai lệch nhất quán giữa hai nửa. B1 hai tên trượt ngưỡng giải thích đa số R. Không xác định được quy luật không nhãn từ phép gán này.

## Kiểm tra trực tiếp với thứ hạng

[Thiết kế](role_permap-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_permap_report.py) · [Kết quả](role_permap.txt). B1, 601 tên. Mỗi tên sketch đứng đầu chọn đúng một bảng xếp hạng có sẵn. Với toàn bộ nhãn, cận tối ưu AP của một hoán vị là 67,318 dưới 68,803 của B1 đủ phân bố. Loại hướng này. Chéo nguồn, tối ưu C đạt 57,746 so với giữ tên 58,398, Δ −0,652 [−3,139, 2,101]. Tối ưu AP đạt 65,779 mặc dù ΔC chỉ +2,009. Tuy nhiên hai mục tiêu dùng tập photo khác nhau.

## Kiểm tra trên cùng 17.100 photo

[Thiết kế](role_permgallery-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_permgallery_report.py) · [Kết quả](role_permgallery.txt). Với cùng 14.179 sketch, giữ nguyên tên đầu và bảng thứ hạng liên tục khi đánh giá. Chỉ thay tiêu chí để gán tên. Khi đổi sang đủ gallery và cân theo số sketch, tối ưu tương phản đạt 61,126. Không thể gán chênh lệch với 57,746 cho riêng việc thêm photo vì cách cân nguồn cũng đổi. Tối ưu AP nhị phân đạt 62,806. Mỗi tên tách gallery thành nhóm mà tên đó đứng đầu và phần còn lại. AP nhị phân lấy kỳ vọng trên mọi hoán vị trong từng nhóm, kiểm tra bằng duyệt hết đến 9 ảnh. Tối ưu AP theo thứ hạng liên tục đạt 65,779.

## Tác động của ràng buộc một–một

[Thiết kế](role_permfree-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_permfree_report.py) · [Bảng](role_permfree.txt). AP liên tục trừ AP nhị phân trong bảng là chênh mAP thực của hai phép gán khác mục tiêu, cả hai đều được chấm bằng thứ hạng liên tục.

| Hệ | Ánh xạ | Nhị phân | Liên tục | Δ [95%] |
|---|---|---:|---:|---:|
| B1 | Một–một |62,81|65,78|2,97 [1,89, 4,07]|
| W₀ | Một–một |63,74|66,71|2,97 [1,75, 4,47]|
| B1 | Nhiều–một |68,56|70,33|1,77 [−1,88, 6,36]|
| W₀ | Nhiều–một |71,23|73,86|2,63 [−0,75, 6,70]|

Dấu dương qua 50 cách chia cùng 25 lớp kể cả cận bảo thủ với hòa ở phép gán tự do. Bootstrap 5.000 lượt seed 42 ghép lớp, giữ ánh xạ và gallery cố định, không đo sai số tái chọn ánh xạ. Nguồn sketch mỗi lớp chia đôi, cùng gallery có nhãn ở cả hai chiều. Không phải tập đánh giá độc lập. Giữ ảnh trùng. Không có Z trong đối chứng AP vì thiếu bảng AP từng từ cho Z. Không thể suy rộng kết quả theo lớp khi bỏ song ánh. Cần kiểm tra thông tin nằm trong phần thứ hạng sau tên đầu ở cấp photo, trước khi thiết kế phương pháp.
