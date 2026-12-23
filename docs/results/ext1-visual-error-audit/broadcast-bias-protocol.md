# Tách hằng số học sẵn khỏi trung bình phụ thuộc ảnh

Phân tích sau khi phần U trong [phân rã chính](broadcast-protocol.md) có tác dụng dương rõ trên sketch và lợi ích lớn hơn phía photo. Chưa biết tác động từng phần của U. Mục đích là kiểm chứng xem thông tin có phụ thuộc ảnh hay chỉ do đổi gốc của vector patch. Không đề xuất cách chấm khác hay thử thêm tầng.

[ALTI](https://aclanthology.org/2022.emnlp-main.595/) và [DecompX](https://aclanthology.org/2023.acl-long.149/) phân tích cách phân bổ vector và bias trong Transformer. Ở đây bias được giữ thành nguồn riêng để đo thứ hạng của CLIP theo từng miền.

Gọi $z_j$ là đầu ra LayerNorm đầu của block 11 ở nguồn j, gồm cả CLS. Ký hiệu $\beta$ là bias của LayerNorm, $W_v,b_v$ là phép lấy value và $W_o,b_o$ là phép chiếu đầu ra, tất cả từ CLIP đóng băng. Tách đại số trước khi thay đổi trọng số attention.

$$
B=W_o(W_v\beta+b_v)+b_o\\
Z=W_oW_v\left(\tfrac{1}{50}\sum_j z_j-\beta\right)\\
U=B+Z.
$$

B có thể tính chỉ từ checkpoint. Z phụ thuộc trạng thái ảnh và bao gồm cả mã vị trí, CLS cùng các phép tính ở tầng trước. Z có thể còn hướng giống nhau ở nhiều ảnh. Vì thế tác dụng dương của Z chưa chứng minh việc truyền đúng nội dung riêng từng ảnh.

- Tám phép đối chứng mỗi miền thay U bằng B hoặc Z, giữ đủ tổ hợp G, R. Hai đầu mút kiểm tra vẫn là 000 và 111. Không đổi đường qua MLP. Vẫn chỉ dùng Ext‑1, mỗi ảnh độc lập và xếp hạng đủ gallery như trước.
- Giống [phép tách của G](broadcast-cls-protocol.md), lần này thay vị trí U bằng trung bình hai thứ tự B rồi Z và Z rồi B trong cả sáu hoán vị U, G, R. Kiểm tra đóng góp B và Z cộng thành tác động của U ở từng truy vấn, đồng thời tính tỷ số chuẩn và hình chiếu lên U.
- Đặt sáu khoảng mAP đồng thời 95% với Bonferroni, bootstrap ghép 25 lớp, 50.000 lượt seed 42. Phân biệt phần có bằng chứng giúp sketch khi khoảng tương ứng dương với phần có bằng chứng giúp sketch nhiều hơn photo khi cả khoảng chênh lệch dương. Không dùng điểm tốt nhất trong các đối chứng làm ứng viên.
