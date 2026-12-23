# Vì sao tăng biên ghép đúng vẫn không tăng mAP?

18/12/2026 · research/sketch-evidence-constraint · e04f01ef · T4 · Ext‑1 phát triển · [Tiền đề](role_assignment.md) · [Kế hoạch phân tích](role_chain-plan.md) · [Bảng](role_chain.txt) · [Đăng ký MVP](role_constrain-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_constrain.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_constrain_report.py) · [Số liệu](role_constrain.txt)

**Loại MVP và hướng chỉ giảm đóng góp của các từ mà sketch giảm xác suất.** CLIP ViT‑B/32 đóng băng, đầu vào RGB chuẩn, không augmentation, không ảnh tham chiếu, không dùng phân bố gallery, giữ trùng. Nhãn chỉ vào sau khi tính điểm. Mỗi ảnh đi qua CLIP một lần. Dùng lại cùng 33.121 từ và prior μ của z. CI95 bootstrap ghép 25 lớp 5.000 lượt seed 42. Tất cả đều là phân tích thăm dò trên Ext‑1.

Gọi p là phân bố từ của sketch, L là tỷ số giữa phân bố từ của photo và μ. Nhóm A gồm các từ có p>μ, B là phần bù, b=p(B). Với t tỉ lệ pL, tách KL(p∥t) thành phần đổi khối lượng giữa A,B và hai phần đổi tỷ lệ trong A và trong B. Ở [phép ghép hai nguồn](role_chain.txt), hiệu ghép đúng trừ ghép chéo của thành phần trong B là −0,01676 trong lớp và −0,23362 giữa lớp. Chỉ thành phần này âm qua CI ở cả hai phép đo.

Giữ nguyên tỷ lệ từ trong B khi cập nhật bằng photo. Tối đa hóa Eᵣ log L − KL(r∥p) với r(·|B)=p(·|B) cho điểm sau khi lấy hàm mũ

$$K_1=\sum_{w\in A}p_w L_w + b\exp\left(\mathbb E_{p(\cdot|B)}\log L\right).$$

Đây là nghiệm một bài toán ràng buộc, không có hệ số chọn theo tập đánh giá. Mỗi cặp cần hai phép nhân vô hướng trên từ điển. Không dùng kết quả truy hồi bước trước. Cùng nhân μ nhỏ nhất như z trước khi chấm.

| Phương pháp | mAP | P@100 | Phân biệt nguồn (%) |
|---|---:|---:|---:|
| z |78,0138|80,1760|54,9265|
| Ràng buộc |77,9701|80,1951|54,9238|

Chênh mAP −0,04372 [−0,07401, −0,01712], thắng 8/25 lớp. Với log điểm vẫn −0,04369. Hơn B1 9,167 và hơn B1 × W0 3,302 điểm, nhưng thua trực tiếp z. Không dùng chênh với baseline yếu hơn để tuyên bố đóng góp.

## Sai lệch giữa dự báo bằng biên và sự thay đổi thứ hạng

[Chi phí ràng buộc](role_costgap.txt) làm tăng biên log trung bình trên cặp nguồn từ 0,334 lên 0,353 trong lớp và từ 9,892 lên 10,904 giữa lớp. Nhưng [phân rã theo thứ hạng](role_rankbound.txt) cho thấy 0,368 trong 0,482 đơn vị tăng biên trên toàn gallery (76,4%) đến từ ảnh sai đã đứng sau mọi ảnh đúng. Những ảnh này không còn đóng góp lỗi để sửa. Ảnh sai nằm xen giữa ảnh đúng thu lại 0,134 mAP và làm mất 0,175. Tổng thay đổi do nhóm này là −0,041. Phần tư cuối các hạng ảnh đúng mất 0,030. Đối chiếu AP từng lớp với evaluator sai khác nhỏ hơn 6,2 × 10⁻⁹.

Đặt F bằng tổng đóng góp của A trên cùng thang với z. Nếu điểm mới luôn thuộc [F,z], AP cao nhất bị chặn bởi giữ ảnh đúng ở z, đặt ảnh sai tại F và ưu tiên ảnh đúng khi hòa. Thật vậy, mỗi ảnh đúng thứ j luôn phải chịu ít nhất số ảnh sai có F lớn hơn điểm z của ảnh đúng thứ j theo thứ tự gốc. Trên các bảng float32, lấy min(F,z) để bao sai khác số học. Cận tăng trên Ext‑1 là +0,584 [0,413, 0,794] kể cả ưu thế hòa +0,014. Cận cho khoảng điểm MVP thực là +0,525. Không áp dụng cho phép đổi biểu diễn thay cả phần A. Đây là cận dùng nhãn sau chấm, không có giá trị như một phương pháp.

[Kế hoạch](role_rankbound-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_rankbound.py) · [CPU](../../../experiments/ext1_pair_replay/role_rankbound_report.py) · [Dữ liệu](role_rankbound.npz)

[Kiểm tra cận độc lập trên CPU](../../../experiments/ext1_pair_replay/role_interval_check.py) đã đối chiếu giá trị cực đại của AP bằng phân số chính xác trên 18.144 trường hợp gồm 4 ảnh, các khoảng điểm có đầu mút 0, 1, 2, mọi nhãn không suy biến và mọi thứ tự khả thi kể cả hòa. Đây là kiểm tra công thức, không đánh giá thêm dữ liệu.
