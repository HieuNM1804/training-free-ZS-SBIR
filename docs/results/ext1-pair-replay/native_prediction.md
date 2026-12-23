# Khi đối chứng cùng lớp đảo dấu vì tập ảnh được dùng làm mẫu vẽ

18/12/2026 · Chỉ Ext‑1 phát triển · research/native-sketch-prediction trên e04f01ef · T4. [Kế hoạch](native_prediction-plan.md) · [GPU](../../../experiments/ext1_pair_replay/native_prediction.py) · [Dữ liệu](native_prediction.npz) · [CPU](../../../experiments/ext1_pair_replay/native_prediction_report.py) · [Bảng](native_prediction.txt) · [Kiểm tra cơ cấu ảnh](../../../experiments/ext1_pair_replay/native_selection_report.py) · [Phân rã](native_selection.txt)

Kiểm tra lại [dự báo một chiều](opposite_text.md) trên đúng 32.875 từ đơn trong CLIP. Không dùng danh sách 601 từ để lọc, phân nhóm hay đặt prior. Mỗi từ trong khoảng nội suy được so với hai từ lân cận tại cùng logit ảnh. Tín hiệu là sai khác logit của từ trên ảnh thực ở miền kia so với một nhóm đối chứng, sau nội suy và nhân với dấu dự báo từ quan hệ text. Tín hiệu dương biểu thị dự báo tốt hơn ở mức tương đối cục bộ. Khối lượng được đo trung bình là 93,84% trên sketch, 86,55% trên photo.

| Đầu vào | Khác lớp | Cùng lớp nhưng khác ảnh nguồn | Chỉ so với 99 nguồn còn lại |
|---|---:|---:|---:|
|Sketch, cân mỗi truy vấn|−0,0397 [−0,0871, 0,0104]|+0,0480 [0,0303, 0,0677]|−0,0122 [−0,0188, −0,0054]|
|Sketch, cân mỗi nguồn|−0,0386|+0,0475|−0,0126|
|Photo, cân mỗi nguồn|−0,2223|−0,0196|−0,0199|

**Loại.** Đặc hiệu theo chiều có thật trong phép so sánh, nhưng mức dự báo tuyệt đối trên đích khác lớp không vượt 0. Ở chiều sketch sang photo, nếu xét cả ảnh bổ sung, chúng ta sẽ kết luận nhầm rằng tín hiệu này dự báo chi tiết riêng của đối tượng.

## Phân rã kiểm chứng

Với n photo cùng lớp, 100 trong số đó có sketch. Gọi S là hiệu giá trị của ảnh nguồn so với 99 nguồn khác, G là chênh trung bình giữa 100 nguồn và phần ảnh còn lại. Chênh so với tất cả n−1 ảnh khác cùng lớp bằng 0,99 n S/(n−1) + (n−100) G/(n−1). Phần thứ nhất là −0,0121 [−0,0186, −0,0054]. Phần thứ hai là **+0,0601 [0,0446, 0,0776]**. Tổng +0,0480. Dấu dương xuất phát từ khác biệt giữa hai nhóm photo, chưa cho biết khác biệt về chất lượng, tư thế hay phông nền.

Đối chiếu với thí nghiệm chính 78,014, các vị trí đúng là ảnh nguồn có precision trung bình 79,60%, ảnh bổ sung 77,75%. So với đối chứng cùng hướng 74,594, mức tăng 3,420 gồm +0,491 trên vị trí ảnh nguồn và +2,929 trên vị trí ảnh bổ sung. Phần lớn photo là ảnh bổ sung nên không diễn giải tỷ trọng này như độ hiệu quả riêng mỗi phía. Cả hai nhóm cùng tăng. Không lấy thông tin nhóm ảnh vào thuật toán, không loại hoặc hạ trọng số bất kỳ ảnh trùng nào. Bootstrap 25 lớp 5.000 lần seed 42.
