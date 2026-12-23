# MLP bù theo một hướng nhưng tổng thay đổi lại lớn hơn

18/12/2026 · research/spatial-vote-mediation tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](route_symmetric-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_symmetric.py) · [Kết quả](route_symmetric.npz) · [CPU](../../../experiments/ext1_pair_replay/route_symmetric_report.py) · [Bảng và CI95](route_symmetric.txt)

## Khi đảo chiều can thiệp

Trong [phép đo ban đầu](route_mediation.md), chọn hai tên a và b bằng thứ tự z của NN rồi xem điều gì xảy ra khi thay N bằng F. Đổi lại, chọn theo FF và thay F bằng N. Ở cả hai thí nghiệm chỉ xét những trường hợp phần patch riêng với cách đọc mới ưu tiên b. Các tập ảnh được chọn có thể khác nhau.

| Chiều | Miền | Số ảnh được chọn | Cách đọc patch ban đầu cũng ưu tiên b | MLP chặn trong số lần không đảo cuối cùng | Đổi thứ tự cuối |
|---|---|---:|---:|---:|---:|
|N → F|Sketch|3.982|86,82%|20,53%|28,30%|
|N → F|Photo|4.198|84,68%|20,58%|28,35%|
|F → N|Sketch|3.950|88,73% [86,13, 90,85]|4,31% [3,27, 5,56]|32,38%|
|F → N|Photo|4.200|84,88% [81,45, 88,23]|5,87% [4,03, 7,91]|26,64%|

Chiều đảo vẫn có đa số phiếu trùng và thiểu số bị MLP chặn. Mức độ phụ thuộc mạnh vào điểm xuất phát. Thậm chí ở chiều F → N, chênh a trừ b do đường trực tiếp là +0,099 trên sketch và +0,044 trên photo, còn chênh do MLP là −0,344 và −0,230. Không thể coi con số 20,5% hoặc dấu của hiệu ứng một đường trên tập đã chọn là thuộc tính chung của MLP.

## Bỏ điều kiện hai tên

Đo trên mọi ảnh, không cần nhãn từ đúng. Gọi $Z_{ij}$ là CLS đã chiếu và chuẩn hóa từ $H_i+M_j$ như trước. Lấy $D=(Z_{FN}-Z_{NN}+Z_{FF}-Z_{NF})/2$ và $M=Z_{FF}-Z_{NN}-D$. Đo trong không gian 512 chiều hoặc nhân mỗi vector với 100 lần bảng text đã trừ trung bình theo 33.121 tên, tương đương loại dịch chuyển logit chung. Các prior cố định triệt tiêu. Để kiểm tra vai trò chuẩn hóa, dùng thêm thay đổi H và MLP chỉ qua phần tuyến tính của ln_post và projection.

$$\rho=-\frac{\sum_x \langle D_x,M_x\rangle}{\sum_x\|D_x\|^2},\qquad R=\frac{\sum_x\|D_x+M_x\|^2}{\sum_x\|D_x\|^2}=1-2\rho+\frac{\sum_x\|M_x\|^2}{\sum_x\|D_x\|^2}.$$

| Không gian | Miền | ρ | ρ trừ kỳ vọng sau hoán vị M trong miền | R |
|---|---|---:|---:|---:|
| Tuyến tính 512 |Sketch|0,161|0,129 [0,094, 0,153]|1,343 [1,263, 1,426]|
| Tuyến tính 512 |Photo|0,135|0,117 [0,099, 0,128]|1,263 [1,206, 1,329]|
| Tuyến tính qua text |Sketch|0,262|0,221 [0,172, 0,248]|1,352 [1,232, 1,474]|
| Tuyến tính qua text |Photo|0,147|0,144 [0,125, 0,154]|1,427 [1,331, 1,520]|
| Chuẩn hóa 512 |Sketch|0,224|0,176 [0,141, 0,196]|1,299 [1,229, 1,377]|
| Chuẩn hóa 512 |Photo|0,175|0,150 [0,131, 0,159]|1,193 [1,150, 1,240]|
| Logit cuối |Sketch|0,331|0,256 [0,203, 0,282]|1,329 [1,230, 1,442]|
| Logit cuối |Photo|0,236|0,190 [0,168, 0,199]|1,222 [1,182, 1,259]|

Tích vô hướng của hai đường trên logit cuối âm ở **89,51% sketch và 94,94% photo**. Tuy nhiên tổng bình phương dịch chuyển giảm chỉ ở 14,35% và 21,09% ảnh. Trung bình tỷ số từng ảnh là 1,344 và 1,207, cùng phía với tỷ số tổng. MLP làm đổi hướng biểu diễn. Dù phản ứng bù mạnh hơn khi ghép đúng ảnh so với ghép ngẫu nhiên trong miền, phép hoán vị này chưa loại trừ thành phần chung cho cùng lớp. Dấu và độ lớn của thay đổi logit chưa chỉ ra liệu thứ tự ảnh đúng được cải thiện. Xem [đối chiếu trực tiếp với AP](route_mediated_ap.md).

Tính bằng ma trận Gram của bảng text, đối chiếu tích vô hướng tường minh trên 13 hàng mỗi miền, sai số tối đa 3,89 × 10⁻¹⁶. Trạng thái FF và chênh hai tên cũ khớp nguyên, NN dựng lại sai tối đa 4,10 × 10⁻⁷. 14.179 sketch và 17.100 photo đủ bản sao, CLIP ViT‑B/32 đóng băng, RGB nguyên bản với tiền xử lý chuẩn. Bootstrap theo 25 lớp, 5.000 lượt seed 42, tính lại kỳ vọng hoán vị trong từng mẫu. Khoảng tin cậy trên tập phát triển, chưa điều chỉnh so sánh nhiều lần.
