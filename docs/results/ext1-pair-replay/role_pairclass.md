# Hai tên cạnh tranh có đổi thứ tự khi đổi lớp?

23/12/2026 · `research/source-excluded-kernel` trên `4922e206` · Ext‑1 phát triển, CPU trên kết quả hai T4. [Giữ sketch](role_recipient-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_recipient_report.py) · [Bảng](role_recipient.txt) · [Đổi nguồn](role_pairidentity-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_pairidentity_report.py) · [Bảng](role_pairidentity.txt) · [Đổi lớp](role_pairclass-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_pairclass_report.py) · [Bảng](role_pairclass.txt).

Dùng lại [các ứng viên sau hạng hai](role_farname.md). Mỗi ứng viên đến từ bản vẽ khác cùng nguồn. Giữ nguyên sketch nhận và so từng cặp tên khác nhau. Từng phương án đổi riêng trọng số của tên nhận với tên đứng đầu. Đo AP của riêng sketch nhận trên đủ gallery, lấy trung bình các cặp trong sketch, các sketch trong nguồn rồi các nguồn. Dùng nhãn, ID nguồn và AP ở bước chẩn đoán. Không đưa vào truy hồi.

Trên 2.753 sketch B1 và 4.599 sketch Z, phiếu attention tương đối so với chọn theo xác suất tăng −0,04 [−1,46, 1,32] và +0,33 [−0,58, 1,27]. Bác bỏ khả năng chọn ổn định theo phiếu này. Nếu chọn theo AP thực của đúng sketch, chênh so ngẫu nhiên là +6,00 và +5,25.

## Cùng hai tên, đổi nguồn và đổi lớp

Tham chiếu khác nguồn cùng lớp chỉ có cho 3.334/7.524 lượt đối chiếu B1 và 5.628/15.397 lượt Z. Loại trọn nguồn ảnh hiện tại khi tính chênh AP trung bình của hai tên. Chọn theo dấu ở các nguồn khác đạt +6,66 so ngẫu nhiên trên B1 và +6,61 trên Z, bằng 97,28% và 97,87% lợi ích tối đa khi biết AP của từng phương án. Đây là tỷ số giữa hai chênh lệch, không phải xác suất chọn đúng.

| Hệ | Cặp tên khác nhau | Sketch | Lớp | Cùng lớp khác nguồn | Lớp khác | Hiệu [95%] |
|---|---:|---:|---:|---:|---:|---:|
| B1 |135|617|22|+5,14|−2,76|7,90 [3,83, 12,83]|
| Z |88|446|16|+5,91|−5,13|11,04 [3,87, 16,71]|

Bảng chỉ xét trường hợp có cả hai tham chiếu. Cùng gallery có nhãn, bootstrap ghép lớp 5.000 lần seed 42, giữ tham chiếu cố định. Dấu ưu tiên đảo ở 66,00% và 80,81% theo trọng số đã nêu. Chưa chứng minh nguyên nhân thuộc về CLIP vì AP định nghĩa ảnh đúng theo lớp. Mọi chênh lệch ở đây thuộc nhóm chẩn đoán, không phải gain mAP toàn bộ tập hay phương pháp suy luận.

[Đối chứng bổ sung](role_ranknull.md) cho thấy xếp ngẫu nhiên trên cùng gallery cũng tạo hiệu ứng đảo dấu. Không diễn giải đảo dấu là lỗi nội tại của CLIP.
