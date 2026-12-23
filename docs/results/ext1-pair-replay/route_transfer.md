# Chọn vị trí bằng truy vấn cố định dự báo tốt hơn cách gọi tên của miền kia

18/12/2026 · Ext‑1 phát triển · research/naming-route-decomposition trên e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. [Kế hoạch](route_transfer-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_transfer.py) · [Tổng theo lớp](route_totals.npz) · [Mã tổng hợp](../../../experiments/ext1_pair_replay/route_totals.py) · [CPU](../../../experiments/ext1_pair_replay/route_transfer_report.py) · [Số liệu](route_transfer.txt)

**Tín hiệu chọn vị trí bằng truy vấn cố định vượt các đối chứng đã đặt ở cả hai chiều.** Ở những tên mà đầu ra CLIP hiện tại chấm gần bằng nhau, phần ưu tiên theo vị trí này dự báo tên nào được ảnh cùng lớp ở miền kia ưu tiên so với các ảnh khác lớp. Phép thử không đo trực tiếp mAP, không bao phủ từ đứng đầu và không đủ để xác định cách sửa toàn bộ ảnh.

## Tách nội dung và vị trí

Dùng OpenAI CLIP ViT‑B/32 đóng băng, RGB gốc với tiền xử lý chuẩn như baseline. Không chuyển xám, không tính biên ảnh. Giữ cố định 49 patch ở đầu vào block cuối, cùng key và value. Mỗi head có ba phân bố trên 49 vị trí. U là đều, N dùng CLS đã được cập nhật qua 11 block, F dùng CLS sau khi cộng vị trí và ln_pre ở đầu mạng. Cả N và F đều điều kiện trên 49 patch, chưa tính cạnh CLS tự đọc. Với một phân bố a, đóng góp đã chiếu là

$$D(a)=P\left(\underset{h}{\mathrm{concat}}\sum_{i=1}^{49}a_{hi}v_{hi}\right),\qquad D(a)=D(U)+D(a-U).$$

P gồm ma trận output attention, trừ trung bình theo kênh, nhân gain của ln_post và chiếu sang không gian CLIP. Bỏ bias value và output. Từng phép đọc được chuẩn hóa L2 độc lập sau bước này. [Gandelsman và cộng sự, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5085a2b8c298edeadc46b9ffe6df5f64-Abstract-Conference.html) đã phân tích đóng góp tuyến tính của attention trong CLIP. Đối chứng ở đây đổi nguồn truy vấn và tách ảnh hưởng phân bố vị trí đến việc chuyển tên xuyên miền. Không suy ra toàn bộ CLS là tổng của hai thành phần này.

## Phép đo

Với từng ảnh, xếp các tên riêng trong hai nhóm O và E theo logit CLS gốc. Cho từ j có hai hàng xóm ở hai phía, nội suy theo logit gốc giữa hai hàng xóm. Tính R bằng mức vượt nội suy của đáp ứng từ theo đầu đọc đang xét. Ở miền đối diện tính trung bình logit của ảnh cùng lớp khác nguồn trừ trung bình ảnh khác lớp, rồi lấy phần vượt nội suy Y với cùng các trọng số. Dùng dấu của R dự báo Y. Chỉ số là trung bình của $\mathrm{sign}(R)Y$, cân theo posterior p của [z](refine_measure.md) trên các từ đủ điều kiện trong mỗi ảnh rồi cân đều ảnh. Chỉ số dương cho thấy liên hệ cùng chiều.

| Đầu đọc | Sketch dự báo photo | Photo dự báo sketch |
|---|---:|---:|
| U |0,313|0,435|
| N |0,440|0,538|
| F |0,509|0,646|
| N trừ U |0,387|0,363|
| F trừ U |0,496|0,601|
| (F trừ U) so với (N trừ U) |+0,109 [0,053, 0,167]|+0,238 [0,161, 0,312]|
| (F trừ U) so với U |+0,183 [0,060, 0,320]|+0,166 [0,100, 0,237]|
| F so với N |+0,069 [0,033, 0,106]|+0,108 [0,065, 0,151]|

So sánh chính giữa hai thành phần vị trí dương ở 21/25 lớp ở mỗi chiều. Khi trừ vector trung bình của mỗi phép đọc trong miền để kiểm tra thiên lệch chung, chênh vẫn +0,091 và +0,212. Tâm miền chỉ dùng trong đối chứng. Từng phép đọc chính trên một ảnh không cần phân bố ảnh khác.

Khối lượng p đủ điều kiện trung bình 70,92% với sketch và 54,82% với photo. Khoảng nội suy trung bình 0,478 và 0,666 theo đơn vị logit, có thể rộng hơn ở đầu danh sách. Y có thể chứa ảnh hưởng độ cong theo logit gốc hoặc tần suất xuất hiện tên. Kết quả gộp trong hai miền có chung lớp, không phải hai lần kiểm chứng độc lập. Chưa thể nói F thay thế được CLS. [Phép thử tiếp theo](route_reversal-plan.md) xét khi F và CLS thực sự bất đồng ở hai tên đầu.

## Xác minh

Sai số CLS chuẩn so với cache là 0, sai số F tối đa 1,32 × 10⁻⁷, sai số phân rã trước chuẩn hóa 1,64 × 10⁻¹⁵. Có 14.179 sketch, 17.100 photo, giữ trùng. Nhãn và chỉ mục nguồn chỉ dùng cho phép đo sau trích xuất. Bootstrap 25 cụm lớp đầu vào, 5.000 lượt seed 42, giữ tập ở miền đối diện cố định. Đã tải và kiểm SHA‑256 cho thống kê theo lớp đủ để tính lại bảng. File per-image trên Kaggle có SHA‑256 821eeb67373e936e5b741009c312eeb70fdb1a4d00f23e131c4ae20266225fb4. Bản tải từng ảnh đã dừng vì đường truyền chậm. Khi có file này ở local, mã báo cáo tự đối chiếu từng tổng.
