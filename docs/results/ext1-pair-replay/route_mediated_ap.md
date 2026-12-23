# Tách đường attention và MLP bằng thứ hạng trên toàn gallery

[Tương tác khi xếp hạng](route_factor.md) · [Thang đo](route_offset.md) · [Cặp sai kéo dài](route_xor.md) · [Đổi truy vấn tự nhiên](role_exchange.md) · [Đối chứng theo nguồn](role_peer.md)

18/12/2026 · research/spatial-vote-mediation, nền e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](route_mediated_ap-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_mediated_ap.py) · [Tổng theo lớp](route_mediated_ap.npz) · [CPU](../../../experiments/ext1_pair_replay/route_mediated_ap_report.py) · [Số liệu](route_mediated_ap.txt)

**Chưa đủ bằng chứng để thay phương pháp z.** Tách riêng cách đọc patch và giữ đáp ứng MLP gốc (FN) cho 78,784 mAP nhưng chênh với NN là +0,770 [−0,390, 1,885]. Cách tách này không vượt tiêu chí với phương pháp mẹ. Không dùng FN làm phương pháp chính.

## So sánh trên cùng đầu vào

Giữ ViT‑B/32, 14.179 sketch, 17.100 photo bao gồm mọi ảnh trùng, không ảnh seen hoặc bộ tham chiếu. Mỗi ảnh được xử lý với RGB và tiền xử lý chuẩn. Không thay pixel, không augmentation. Trên cùng token đầu vào của block cuối, N đọc attention như mô hình gốc. F chỉ đổi phân bố 49 patch bên trong mỗi head bằng truy vấn từ CLS ban đầu. Tổng attention vào patch từng head và cạnh CLS tự đọc không đổi. i là trạng thái CLS $H_i$ gồm attention và residual, j là nguồn đáp ứng MLP $M_j$ tính từ $H_j$ **trên cùng ảnh**. Đưa $H_i+M_j$ qua các phép chuẩn hóa và chiếu gốc. NN là điểm gốc, FF là can thiệp có cập nhật đầy đủ MLP. FN và NF là hai đối chứng chéo đường truyền.

| Trạng thái áp dụng cho cả hai miền | Cosine CLS | P@100 cosine | z | P@100 z |
|---|---:|---:|---:|---:|
| NN |30,161|41,414|78,014|80,176|
| FN |45,666|57,406|78,784|80,037|
| NF |31,318|44,850|72,995|78,278|
| FF |45,782|58,876|78,289|79,792|

Chỉ dùng một phép đối sánh cho mỗi cột. Cosine CLS là đối chứng trực tiếp cho can thiệp CLS. Mốc thuần ảnh mạnh hơn là [R 72,526](radial.md) đọc từ patch. Chênh +15,506 [12,629, 18,404] khi thay NN bằng FN trong cosine CLS dương ở cả 25 lớp, vẫn thấp xa R. Kết quả ngữ nghĩa dùng [cùng z](refine_measure.md) cho cả bốn trạng thái, gồm 601 tên Open Images và 32.520 từ bổ sung từ tokenizer. Với z, FN vượt FF 0,495 [0,025, 1,008] nhưng chưa vượt NN ổn định. P@100 giảm 0,139 so với NN. NF làm giảm 5,018 [3,393, 6,747] mAP so với NN. Đây là trạng thái hoán đổi nhân tạo, không diễn giải thành chi phí MLP gây hại trong CLIP gốc.

## Độ phụ thuộc giữa hai đường

Với AP từng query, tính $D=(FN-NN+FF-NF)/2$, $M=(NF-NN+FF-FN)/2$. Tổng là FF − NN. Tính $I=FF-FN-NF+NN$ để đo mức thay đổi khi đảo thứ tự thay hai thành phần. Các chênh trong bảng là điểm mAP, R là tỷ lệ tổng bình phương của D + M so với D. R phụ thuộc vào cả hai thứ tự thay.

| Đầu đọc và miền thay | D | M | I và CI95 | Lớp I dương | R và CI95 |
|---|---:|---:|---:|---:|---:|
|Cosine CLS, cả hai|14,985|0,637|−1,042 [−1,529, −0,572]|4|1,171 [0,952, 1,403]|
|z, cả hai|3,032|−2,757|4,524 [3,178, 5,999]|24|0,758 [0,566, 1,012]|
|z, chỉ sketch|1,130|−1,124|1,666 [0,837, 2,651]|22|1,200 [0,911, 1,665]|
|z, chỉ photo|1,887|−1,548|2,678 [1,602, 3,858]|22|0,114 [0,074, 0,179]|

Với z ở photo, phần bù theo hướng của D vượt kỳ vọng sau hoán vị trong mỗi lớp 0,478 [0,403, 0,586] và trong mỗi nguồn 0,377 [0,312, 0,464]. Tuy vậy, so cùng một đường cụ thể từ NN sang FN và FF chỉ ở photo, thay đổi AP lần lượt +0,548 và +0,340, cả hai CI chứa 0. Biến động bình phương giảm so với D không có nghĩa MLP đã ngăn một mức tăng mAP có thể đạt được.

**I = 4,524 là tương tác trên AP.** D không phải hiệu năng một hệ. Việc ghép chéo H và M có thể tạo trạng thái ít gặp. Cũng có thể xếp hạng sinh ra I ngay khi các thay đổi log điểm cộng tính. [Kiểm tra tương tác theo tầng](route_factor.md) và [đối chứng dịch chung theo photo](route_offset.md) tách hai khả năng này.

## Tái lập

Chấm toàn bộ query bằng evaluator chuẩn, đối chiếu các batch định kỳ bằng hàm chấm từng hàng. Bootstrap ghép 25 lớp truy vấn 5.000 lượt seed 42, gallery giữ nguyên. Khoảng tin cậy chưa hiệu chỉnh sau quá trình phát triển. Tệp ảnh không thay đổi. Các lớp, ID nguồn và hoán vị chỉ dùng ở bước đánh giá.

Lần đầu hoàn tất GPU nhưng bước chép kết quả bị chặn do trùng tên với [thí nghiệm cũ](route_rank-plan.md). Kết quả lần đầu nằm trong gói lấy về có SHA‑256 86138685b2d21edb0ffa0b2a6ecf5bd81dc12451455bdba805e5050c4862fe92, mã lần đầu 7b5dd0dea94e7fdd9f5f3f98cc6281f7369308a9f013ff78ecd39743009255b3. Giữ số liệu cũ, tách tên đầu ra mới và chạy lại. Đối chiếu cả hai gói, 28 trường dữ liệu và mã kiểm tra trùng tuyệt đối, chỉ trường hash mã nguồn đổi do đổi tên đầu ra. Sáu tệp theo truy vấn khớp từng byte. NN và FF của z khớp cả bốn chỉ số với [lượt gốc](ordered_spatial.md) ở mọi truy vấn.

## Giới hạn kiểm soát tập độc lập

Khi kiểm tra trùng ý tưởng sau khi đã chốt và khởi chạy các phép đo này, lệnh xem đầu một số tài liệu cũ đã in cả hàng B1 của một bảng nhiều split, gồm TU và Ext‑2. Điều này vi phạm yêu cầu không xem kết quả TU dù không chủ động mở tập đánh giá. Không chép số sang đây, không dùng trong thiết kế, lựa chọn, đối chứng hoặc chấm. Tất cả đầu vào hình ảnh và số liệu được phân tích ở lượt này là Ext‑1. Không chạy lại hay điều chỉnh theo bộ khác. Không coi quá trình khảo sát tài liệu của lượt này là mù tuyệt đối với số liệu lịch sử. Phạm vi đọc kết quả tiếp theo được thu hẹp về thư mục riêng của Ext‑1.
