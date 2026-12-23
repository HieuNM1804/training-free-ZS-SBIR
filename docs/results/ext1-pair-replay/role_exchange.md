# Cùng cặp photo sai thứ tự, thay CLS ảnh nguồn hay thay câu mô tả?

18/12/2026 · research/depiction-order-substitution trên e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](role_exchange-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_exchange.py) · [Tổng theo lớp](role_exchange.npz) · [CPU](../../../experiments/ext1_pair_replay/role_exchange_report.py) · [Kết quả](role_exchange.txt)

**Trong 12,542 điểm chi phí lỗi còn sai ở cả bốn trạng thái khi photo đúng khác ảnh nguồn, 9,372 [6,865, 12,438] điểm thuộc trường hợp thay câu vẫn sai nhưng thay bằng CLS của ảnh nguồn thì đúng ở cả hai câu.** Trên nhóm này, 71,69% [64,57, 78,77] chi phí cũng được xếp đúng khi chọn đều một bản vẽ khác cùng nguồn, xét các nguồn có bản vẽ thứ hai. Tương ứng 6,717 [5,185, 8,323] điểm trên toàn tập. Các điểm này phân chia lỗi cũ. Không diễn giải thành mAP có thể đạt được bằng sửa mô hình.

## Giao thức

Giữ nguyên [z](refine_measure.md) của gallery, mọi ảnh trùng và thứ tự trước làm tròn. Mỗi cặp một ảnh đúng và một ảnh sai được đánh giá bằng bốn truy vấn. qD là bản vẽ ban đầu qua câu “a drawing of a {t}.”. qP chỉ đổi câu sang “a photo of the {t}.”. sD và sP thay bản vẽ bằng photo nguồn qua hai câu tương ứng. Mọi embedding đều từ CLIP gốc với chuẩn RGB. Ảnh nguồn chỉ được dùng để đối chiếu sau trích xuất. Các truy vấn sD, sP cùng phép thay bản vẽ khác đều cần biết nguồn, không hợp lệ khi triển khai. Hai câu khác cả danh từ chỉ miền và mạo từ, nên chưa tách được hiệu ứng riêng của chúng.

Mỗi lỗi ban đầu có trọng số $1/(m r_p)$ với m là số ảnh đúng trong gallery và $r_p$ là hạng của photo đúng p. [Nhóm kéo dài](route_xor.md) yêu cầu cùng thứ tự sai nghiêm ngặt ở NN, FN, NF và FF. Các cặp có p chính là ảnh nguồn chiếm riêng 0,017 điểm ở nhóm này và 0,013 ở nhóm còn lại. Không xóa photo khi xếp hạng hay tính chi phí. Cột bản vẽ khác lấy kỳ vọng chính xác trong từng nguồn. Một truy vấn không có bản thay, chiếm 0,005 điểm ở nhóm kéo dài và 0,001 điểm trong nhóm còn lại khi p khác nguồn.

| Đối chứng thay truy vấn | Tỷ lệ chi phí được sửa trong nhóm kéo dài | Nhóm còn lại |
|---|---:|---:|
| Đổi riêng câu qP |17,59% [12,18, 24,60]|29,85%|
| Đổi riêng ảnh sD |92,96% [89,27, 96,17]|94,06%|
| Đổi ảnh và câu sP |92,51% [88,67, 95,94]|93,55%|
| Đúng ở sD và sP nhưng vẫn sai ở qP |74,72% [68,20, 80,85]|64,26%|
| Bản khác cùng nguồn, câu gốc |69,21% [62,90, 76,20]|75,19%|

Ngay khi không chọn theo lỗi, với p khác nguồn và các cặp đồng đều trong từng truy vấn, qD xếp đúng 95,836%, qP 94,578%, sD 99,185%, sP 99,162%. Thay ảnh ở câu D tăng 3,349 [2,033, 5,053] điểm phần trăm. Thay câu ở sketch giảm 1,258 [−2,573, 0,019]. Hai thay đổi chênh 4,607 [3,003, 6,390] điểm phần trăm. Đây là tỷ lệ cặp, không phải AP.

## Giới hạn và tiếp nối

Thay ảnh làm thay đổi nhiều thuộc tính cùng lúc. Có thể ảnh nguồn chứa chi tiết mà bản vẽ bỏ qua. Có thể CLIP không đọc được một số nét còn lại hoặc hiểu thành lớp khác. Một bản vẽ được chọn do đang sai có thể kém hơn nhiều bản bất kỳ cùng lớp. [Đối chứng theo lớp](role_peer.md) kiểm tra điểm này trước khi đề xuất sửa CLIP. [Koley và cộng sự, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Koley_How_to_Handle_Sketch-Abstraction_in_Sketch-Based_Image_Retrieval_CVPR_2024_paper.pdf) đã nghiên cứu biến thiên mức trừu tượng. Không gọi việc hai bản vẽ có hiệu năng khác nhau là đóng góp mới.

Đếm 159.295.349.829 bộ. Kiểm tra 168 hàng trên dữ liệu gốc bằng cách tính trực tiếp mọi so sánh, sáu kích thước dữ liệu giả có đồng hạng, đối chiếu toàn bộ chi phí và số cặp với lượt trước. Bootstrap 25 lớp 5.000 lượt seed 42. Lượt đầu SHA‑256 aca6f861556768463165ae21802301133d7a1927e39be185c8d72498f1423764 hết bộ nhớ khi kiểm tra giá trị hữu hạn của ma trận. Đổi sang kiểm tra từng lô rồi chạy lại toàn bộ. CuPy 14.0.1 có cảnh báo API luồng như trước.
