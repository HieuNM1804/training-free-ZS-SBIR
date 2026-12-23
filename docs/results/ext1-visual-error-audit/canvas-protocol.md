# Ô phẳng có mang thông tin lặp lại giữa các nguồn không?

Đặt trước khi đo vector của từng nhóm ô. Nhánh research/empty-patch-context. Chỉ dùng Sketchy Ext‑1 và CLIP ViT‑B/32 đóng băng. Giữ đủ ảnh và token. Không thay đổi đầu vào mạng, không lấy mẫu hay bỏ patch khi mã hóa. Đo sau khi chạy forward chuẩn. Không chấm phương pháp mới trong phân tích này.

[Phép đo biên](shift-size.md) cho thấy khi khôi phục Z, sự thay đổi trên các nguồn khác cùng lớp thường đủ lớn theo hướng sửa đúng. Muốn suy ra một tín hiệu tương tự từ một ảnh cần tìm phần nào của Z ổn định qua nguồn. [Darcet và cộng sự, ICLR 2024](https://arxiv.org/abs/2309.16588) quan sát token tại vùng ít thông tin có thể mang thông tin toàn ảnh. [Test-time registers](https://arxiv.org/abs/2506.08010) chỉnh neuron khi suy luận. [Vision Transformers Need More Than Registers](https://arxiv.org/abs/2602.22394) nêu nguy cơ dự đoán theo nền. Ở đây không thêm token, chọn neuron hay chọn theo chuẩn lớn. Câu hỏi riêng là với cùng đầu vào cục bộ và cùng vị trí, trạng thái ở block 11 của sketch có mang thông tin về **photo** lớp đó từ các nguồn khác hay không.

## Trạng thái đo

Gọi R là các ô 32 × 32 có RGB không đổi và có ít nhất một ô khác cùng giá trị, theo [phép đo cũ](depth.md). N là phần bù. Trên 14.179 sketch, R có từ 2 tới 48 ô. Không gán nhãn ngữ nghĩa cho N. Không áp dụng phép chia này để chọn ảnh hay vị trí trên photo. Đọc value đã chiếu $T_j=W_o(W_v\mathrm{LN}_1(x_j)+b_v)+b_o$ của block 11 trước khi dùng QK. Tính vector trung bình của R, N, cả 49 patch, cả 50 token kể cả CLS và vector CLS riêng. Đầu vào so sánh dùng chung tọa độ của block 11.

Đối chứng vị trí và màu dùng từng ô thuộc R. Nhóm các quan sát có cùng chỉ số patch và cùng màu RGB chính xác, trong từng nửa nguồn riêng. Trừ trung bình từng nhóm sau đó lấy trung bình các sai lệch trên R của từng sketch. Cách này chỉ để đo và không dùng làm đặc trưng truy hồi. Khi áp dụng ngay sau ln_pre trước mọi attention, độ lệch phải gần 0 vì token cùng đầu vào và vị trí. Kiểm tra tính đúng của bước này. Gọi kết quả tương ứng sau block 10 là R có điều kiện.

## Độ đồng thuận giữa các nguồn

Mỗi lớp có hai nửa gồm 50 nguồn theo [phân hoạch đã khóa](disjoint.md). Với mỗi sketch q, đối tác đo y là trung bình bảng 50 token của các nguồn khác ở nửa đối diện cùng lớp. Đo riêng đối tác sketch và đối tác photo. Trong từng nửa, cho trọng số đều theo 25 lớp, 50 nguồn mỗi lớp rồi chia đều giữa các bản vẽ của cùng nguồn. Dùng hệ số

$$
r(x,y)=\frac{\mathbb E\langle x-\bar x,y-\bar y\rangle}{\sqrt{\mathbb E\|x-\bar x\|^2\,\mathbb E\|y-\bar y\|^2}}.
$$

Tính r mỗi nửa rồi lấy trung bình hai chiều. Dịch một vector hằng số khỏi mọi ảnh không làm đổi r, nên đích U và Z tương đương trong thước đo này. Khi so R và N, kiểm soát số ô bằng $m=\min(n_R,n_N)$ trong từng ảnh. Đo chính dùng kỳ vọng moment bậc hai khi chọn đều m ô không hoàn lại. Với n ô có trung bình x, cộng $\frac{n-m}{m(n-1)}\frac1n\sum_j\|T_j-x\|^2$ vào moment bậc hai của trung bình. Nếu n=m=1 thì số cộng bằng 0. Tử số không đổi. Đây là công thức phương sai hữu hạn, không phải thực hiện nhiều lần forward.

Sáu phép đo chính gồm r của R có điều kiện, r của R trừ N khi đã cân bằng số ô và r của R trừ toàn bộ 49 patch khi dùng đủ ô. Mỗi phép có hai loại đối tác. Bootstrap ghép theo 25 lớp, 50.000 lượt seed 42, khoảng đồng thời 95% với Bonferroni. Tính lại trung tâm theo trọng số lớp, giữ nhóm vị trí và phân hoạch nguồn cố định.

Chỉ theo đuổi việc thay bảng 49 patch bằng nhóm R trong đọc thông điệp nếu ba khoảng phía photo đều dương. Nếu chỉ có r có điều kiện dương thì kết luận có dấu hiệu lớp ở những ô có đầu vào cục bộ giống nhau. Điều đó chưa đủ căn cứ loại các ô còn lại. Không chuyển lựa chọn sang nhóm đối chứng bằng cách chọn r cao nhất. Không dùng r thay mAP.
