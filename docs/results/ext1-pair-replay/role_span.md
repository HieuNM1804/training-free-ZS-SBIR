# Vai trò của mẫu câu và giới hạn của việc đổi tọa độ ảnh

22/12/2026 · Chỉ Sketchy Ext‑1 phát triển · CLIP ViT-B/32 · `research/role-span-limit` trên `4922e206` · Hai T4. [Thiết kế](role_span-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_span.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_span.py) · [Báo cáo](../../../experiments/ext1_pair_replay/role_span_report.py) · [Bảng](role_span.txt) · [Sketch](role_span.npz) · [Photo](role_span_photo.npz).

**Ảnh hưởng của mẫu câu đúng vai trò lên truy hồi chủ yếu đến từ phía sketch.** Khi đổi câu photo sang câu bản vẽ ở truy vấn, mAP tăng 4,932 [1,996, 7,998]. Đổi câu bản vẽ sang câu photo ở gallery, giữ nguyên truy vấn, làm mAP thay đổi −0,205 [−0,829, 0,370]. Hiệu hai tác dụng bằng 5,137 [1,847, 8,627]. Hướng bất đối xứng được xác nhận ở mAP@200 với 4,609 [1,432, 7,976]. Không dùng các số này để chọn prompt. Đây là hai câu khác cả danh từ chỉ miền lẫn mạo từ.

## Có thể giải thích bằng một vector ảnh khác không?

X và Y là hai bảng text của câu đúng vai trò và câu kia đã trừ tâm theo μ. Cùng từ điển, scale và prior của [z](refine_measure.md). Với P là phép chiếu lên cột của Y trong tích vô hướng μ, tách X−Y thành G=PX−Y và N=X−PX. G thực hiện được thông qua một biến đổi 512 chiều của ảnh. N trực giao với mọi đáp ứng của Y. Nếu YH=PX, với mọi vector x và y có

$$\|Xx-Yy\|_\mu^2=\|Nx\|_\mu^2+\|Y(Hx-y)\|_\mu^2.$$

Không dùng nhãn, ảnh tham chiếu, học mô hình hay biến đổi RGB. Mỗi lần thay một phía bằng một trạng thái riêng trước softmax, giữ nguyên phía kia. Đối chứng Y+N chỉ dùng để đo tác dụng. Không ghép điểm. Trên đủ 14.179 sketch và 17.100 photo giữ trùng, với đầu ra gốc z khớp từng AP.

| Trạng thái miền bị can thiệp | Sketch @all | Sketch @200 | Photo @all | Photo @200 |
|---|---:|---:|---:|---:|
| Y, mẫu câu của miền kia |73,082|76,788|78,219|81,397|
| Y+G, chiếu tự do |77,294|80,384|78,476|81,391|
| Y+N, chỉ thay phần ngoài |73,763|77,143|77,709|81,109|
| X, mẫu gốc đúng miền |78,014|81,106|78,014|81,106|

Trung bình theo ảnh, N chiếm 24,78% bình phương thay đổi logit trên sketch và 31,68% trên photo. Tỷ lệ tương ứng so tổng logit đã trừ trung bình của X là 11,89% và 12,60%. Khi thêm N sau G, hiệu mAP@all lần lượt +0,719 [−0,384, 1,972] và −0,462 [−0,875, −0,127]. Cả hai khoảng ở @200 đều chứa 0. Chưa đủ bằng chứng để đòi hỏi hay loại bỏ N trong một phương pháp chung. Số điểm tăng trên sketch khi chỉ thay G là 4,212 trên tổng 4,932. Không kết luận G tương đương X qua kiểm định không có ý nghĩa thống kê.

## Cận khi chỉ cho phép vector ảnh có chuẩn tối đa 1

[Thiết kế](role_unitspan-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_unitspan.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_unitspan.py) · [CPU](../../../experiments/ext1_pair_replay/role_unitspan_report.py) · [Bảng](role_unitspan.txt) · [Sketch](role_unitspan.npz) · [Photo](role_unitspan_photo.npz).

Chuẩn của Hx lớn hơn 1 ở cả 31.279 ảnh. Trung bình đạt 137,60 ở sketch và 95,47 ở photo. Sai lầm dễ gặp là kết luận không có vector đơn vị nào tạo được đáp ứng tương tự. Giải chính xác phép chiếu với chuẩn bị chặn bằng phương trình vô hướng đơn điệu. Với A=Yᵀ diag(μ)Y, r=Yᵀ diag(μ)Xx, nghiệm trong trường hợp này là y=(A+λI)⁻¹r với λ dương duy nhất cho ‖y‖=1. Với mọi v trong quả cầu, chi phí của v trừ chi phí của y là

$$ (v-y)^T(A+\lambda I)(v-y)+\lambda(1-\|v\|^2)\ \geq\ 0. $$

Đây là chứng nhận tối ưu cho sai số logit. Không đưa ra cận mAP.

| Phép giải trong Y | Sai số tương đối bình phương sketch | mAP sketch | Sai số tương đối bình phương photo | mAP photo |
|---|---:|---:|---:|---:|
| Tự do |11,894%|77,294|12,595%|78,476|
| Ràng buộc khi giải |12,036%|77,266|12,681%|78,479|
| Chia Hx cho chuẩn sau khi giải |96,913%|67,156|96,022%|35,427|

Ràng buộc chuẩn khi giải chỉ thêm khoảng 0,14 và 0,09 điểm phần trăm sai số. Hiệu mAP so với giải tự do là −0,028 [−0,139, 0,078] và +0,003 [−0,048, 0,053]. Khi chuẩn hóa sau phép giải, các hướng yếu của Y đã chiếm phần lớn độ dài của Hx. Chia tất cả cho chuẩn lớn cắt luôn những thành phần có đóng góp logit cao. So sánh với cách chuẩn hóa này chỉ để kiểm tra sai số hình học. Cả hai phép chiếu trên photo chỉ nhích dưới 0,5 điểm so với z, không ổn định ở 200 hạng đầu. **Không chọn làm phương pháp.**

Lần đầu `role_span.py` (SHA‑256 `86e4fa3d8101dd96c05659dba2d29f6af00fcadc777eabda8e02b361010117ec`) dừng ở kiểm tra điều kiện ma trận Gram trước khi tính mAP. Hai số điều kiện của ma trận văn bản có trọng số là 84.659 và 104.896, bình phương lên khi dùng ma trận Gram. Dùng QR double trực tiếp, không bỏ chiều hoặc đặt hệ số. Sai số lớn nhất của các đẳng thức dưới 1,1 × 10⁻¹³, sai số chứng nhận đối ngẫu dưới 2,9 × 10⁻¹⁵. Sai số so evaluator gốc trên các hàng đối chiếu dưới 3 × 10⁻⁷. Khoảng 95% bootstrap cụm lớp truy vấn 5.000 lần seed 42, gallery cố định.
