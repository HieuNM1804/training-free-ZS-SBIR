# Sau khi loại hai hướng chính, biến thiên patch chỉ đúng lớp của sketch

18/12/2026 · research/within-image-redraw-subspace trên e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](redraw_contrast-plan.md) · [GPU](../../../experiments/ext1_pair_replay/redraw_contrast.py) · [Số liệu](redraw_contrast.npz) · [CPU](../../../experiments/ext1_pair_replay/redraw_contrast_report.py) · [Kết quả](redraw_contrast.txt)

**Có tín hiệu về lớp của ảnh sau khi bỏ hai hướng tổng hợp.** Trên photo bổ sung, độ nhạy theo hướng nối một cặp tâm lớp tăng 5,319 [4,022, 6,695] đơn vị khi cặp đó chứa đúng lớp của sketch so với khi không chứa lớp ấy. Chênh vượt đối chứng đều +2,258 [1,645, 2,944] ở 25/25 lớp. Đây là chỉ số hình học. Việc một hướng phân biệt hai lớp mạnh không cho biết chiều nào chỉ về lớp đúng.

## Kiểm tra đích

Với từng sketch, tính [R từ 49 vị trí](redraw_span.md). Trừ khỏi từng hàng phép chiếu lên không gian sinh bởi CLS và tổng thông điệp patch tuyến tính qua attention gốc. Giữ 80,84% năng lượng ở N. Dùng đúng hai hướng loại đó cho cả N, U và F. Chuẩn hóa lại R theo Frobenius. Gọi $d_{jk}$ là hiệu hai tâm lớp j và k đã chuẩn hóa L2. Mỗi sketch nhận 300 số $512\|R d_{jk}\|^2$. Lấy trung bình trên 24 cặp liên quan lớp neo trừ trung bình trên 276 cặp còn lại. Khi bình quân đều 25 lớp, hiệu ứng nếu chỉ phụ thuộc cặp đích sẽ triệt tiêu vì mỗi cặp xuất hiện ở đúng hai lớp neo.

Chia ngẫu nhiên 100 nguồn mỗi lớp thành hai nửa seed 42, cùng nguồn luôn ở cùng phía. Với neo ở nửa này chỉ dùng đích ở nửa kia, đổi vai rồi lấy trung bình. Tách đích thứ ba gồm 14.600 photo không được dùng làm mẫu vẽ, kiểm tra thêm bằng hai nửa riêng của nhóm này. Giữ nguyên mọi bản trùng và toàn bộ tập khi chấm. Các tâm đích chỉ phục vụ phân tích sau mã hóa.

| Sau bỏ CLS và tổng qua N | Đích là sketch | Đích là photo nguồn | Đích là photo bổ sung |
|---|---:|---:|---:|
| N, attention gốc |5,840|5,455|5,319|
| U, chia đều cùng tổng từng head |3,650|3,108|3,060|
| F, query ban đầu |5,500|5,425|5,287|
| N trừ U |2,189 [1,589, 2,848]|2,348 [1,735, 3,007]|2,258 [1,645, 2,944]|

Trên photo nguồn, N trước chiếu đạt 18,421, sau bỏ CLS còn 14,819. Trên photo bổ sung lần lượt là 17,939 và 14,422. Hai nửa photo bổ sung đo riêng sau cả hai phép chiếu cho 5,302 và 5,308. Trên cả hai quần thể photo, không có hoán vị nào trong 5.000 lượt ánh xạ lớp neo tới lớp đích vượt mức thực của N hoặc N trừ U, p một phía có cộng một là 0,00020. Cùng bootstrap cụm lớp neo seed 42, giữ tâm đích cố định. Các phép kiểm định phụ thuộc nhau. Không kết luận N hơn F và chưa có ước lượng trên lớp độc lập.

## Giới hạn về novelty

[Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916) đã tách đóng góp theo patch và head, [TraceCLIP](https://arxiv.org/abs/2607.26107) đã dùng các đóng góp vào CLS cho tín hiệu cục bộ. [Locate then Correct, ICML 2026](https://proceedings.mlr.press/v306/yeo26a.html) dùng phép chiếu trực giao cho tín hiệu của head được chọn. Phép chiếu tự nó có tiền lệ. Phần đáng kiểm tra ở đây là thông tin về lớp chéo miền còn hiện diện trong những thay đổi vị trí có tổng bằng 0 và đã loại cả hướng CLS lẫn tổng đọc patch. Hai hướng bị loại cũng được tính từ chính sketch nên phép chiếu có thể tự làm thay đổi thiên lệch theo lớp. U chịu cùng phép chiếu. [Thử trên từng cặp photo](role_specific.md) cần xác định được đầu đúng của đoạn nối.

Đầu ra CLS khớp cache, sai số trực giao dưới 2,18 × 10⁻¹⁶, sai số tái tính hiệu 24 cặp trừ 276 cặp dưới 3,51 × 10⁻¹⁴. Không thay ảnh hoặc thêm mô hình.
