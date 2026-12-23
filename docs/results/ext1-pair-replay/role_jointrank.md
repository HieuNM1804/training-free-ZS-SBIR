# Chung vị trí hay chung thứ tự ưu tiên?

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](role_jointrank-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_jointrank.py) · [CPU](../../../experiments/ext1_pair_replay/role_jointrank_report.py) · [Bảng](role_jointrank.txt) · [Dữ liệu](role_jointrank.npz).

**Giữ vai trò của địa chỉ patch như một phát hiện có điều kiện.** Mỗi head ưu tiên 49 patch khác nhau. Có thể ghép các head theo vị trí thật hoặc theo thứ tự ưu tiên riêng. Với cùng một phép lấy kỳ vọng [đã mô tả](role_jointhead.md), cả hai giữ nguyên phân phối từng head và trung bình đầu ra attention. Cách thứ hai sắp đồng thời value và xác suất sau khi ViT đã chạy. Không di chuyển pixel hay thay đổi token trong ViT. Suy luận dùng đại số chính xác và một vector mỗi ảnh. Sự trùng địa chỉ là giữa các head **trong từng ảnh**, không ép sketch và photo phải giống bố cục.

| Biến chung cho cặp head | mAP | mAP@200 | Thắng nguồn (%) | Trùng vị trí trên sketch / photo (%) | Trùng thứ hạng trên sketch / photo (%) |
|---|---:|---:|---:|---:|---:|
| Không |71,273|78,222|61,437|6,29 / 5,50|7,12 / 6,56|
| Theo thứ tự attention |71,408|78,488|61,381|13,29 / 11,56|78,90 / 78,17|
| Theo địa chỉ patch |72,643|78,824|62,166|65,18 / 61,06|14,33 / 12,80|

Bình quân 66 cặp head mỗi ảnh. Sai số biên tối đa 4,45 × 10⁻¹⁶ hoặc nhỏ hơn. Tỷ lệ hòa giữa hai trọng số liền nhau trong thứ tự attention dưới 0,0003% ở cả hai miền. Giữ tất cả 14.179 sketch và 17.100 photo, kể cả bản trùng.

- Theo vị trí trừ theo thứ tự cho **+1,235 [0,718, 1,834] mAP**, tăng ở 20/25 lớp. Thắng ảnh nguồn tăng **0,785 [0,553, 0,999]** điểm phần trăm ở 24/25 lớp.
- Theo thứ tự trừ độc lập cho +0,135 [−0,083, 0,343] mAP và −0,056 [−0,180, 0,063] điểm phần trăm thắng nguồn. mAP@200 tăng +0,266 [0,144, 0,396].
- Theo vị trí trừ theo thứ tự ở mAP@200 chỉ +0,336 [0,002, 0,638]. Hiệu P@100 +0,331 [−0,008, 0,637]. Không ngoại suy độ lớn của lợi ích toàn gallery ra các hạng đầu.

Khoảng 95% ghép 25 cụm lớp, 5.000 lượt seed 42. Điều kiện trên gallery và loạt kiểm tra hậu nghiệm. Biến chung theo thứ tự duy trì sự đồng bộ mạnh mà bỏ phần lớn tương ứng không gian. Điều đó cho thấy đồng bộ ưu tiên tự nó chưa đủ trong phép đọc này. Có thể cùng vị trí vẫn biểu diễn nền hoặc một ngữ cảnh chung. Chưa có chứng cứ xác định bộ phận đối tượng. Không dùng phép thử để chọn lại phương pháp đã loại.
