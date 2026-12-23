# Attention 11 giúp sketch và gây hại cho photo ở đường nào?

**Thử nghiệm 17 bị loại.** Khi chỉ giữ ảnh hưởng của attention qua MLP ở photo, mAP đạt **70,326** trên Sketchy Ext‑1. Mức tăng so với fixed-prefix là **1,167 điểm** [0,549, 1,785]. Cấu hình này chỉ hơn bỏ cả hai đường 0,168 [−0,875, 1,064] điểm. Không đạt mốc 71,39 và hai so sánh bắt buộc vẫn có khoảng chứa 0.

[Đổi từng đường trên sơ đồ](paths.html) · [Giao thức đã khóa](paths-protocol.md) · [Tái lập](reproduce-paths.md) · [17 ứng viên](candidates-17.csv)

## Một thông điệp có hai tác dụng

Gọi X là đầu vào block 11, A là thông điệp attention, M bao gồm LayerNorm thứ hai và MLP. CLIP vừa cộng A vào trạng thái patch, vừa đưa X+A cho MLP. Hai quyết định này tách được bằng một phép đổi điểm cộng. Với một photo ở cấu hình 01, MLP vẫn nhìn thấy X+A. Đầu đọc cuối nhận X cộng kết quả của MLP. Sketch vẫn đi như ban đầu.

$$
U_{ij}=X+iA+M(X+jA),\qquad i,j\in\{0,1\}\\
s(q,g)=F_{\rm fixed}(U_{11}(q))^\top F_{\rm fixed}(U_{01}(g)).
$$

Đầu đọc cố định chỉ dùng 49 patch. Mỗi ảnh được mã hóa độc lập với một lượt mạng và một vector 512 chiều. Không dùng thống kê gallery, ảnh seen, text, gradient hay TTA. Tất cả 14.179 sketch và 17.100 photo đều được giữ, kể cả các chỉ số có nội dung trùng nhau. Đối tác ở 11 khi đổi từng phía.

| Hai đường tại block 11 | Mã | Đổi photo, mAP | Đổi sketch, mAP |
|---|---|---:|---:|
| Giữ cả hai | 11 | 69,159 | 69,159 |
| Chỉ qua MLP | 01 | **70,326** | 68,318 |
| Chỉ cộng trực tiếp | 10 | 69,300 | 68,464 |
| Bỏ cả hai | 00 | 70,159 | 67,880 |

[Bảng đầy đủ](paths.csv) · [Hiệu từng cặp và khoảng 95%](paths-contrasts.csv). Với photo 01, P@100 đạt 78,137 và tỷ lệ tìm lại đúng chỉ số ảnh nguồn trong top 10 là 4,105%. Photo 00 đạt 4,380% ở chỉ số nguồn. Chưa có bằng chứng về cải thiện truy hồi đúng instance so với 00.

Mốc 69,389 trong bảng lịch sử dùng 4.096 ảnh seen để whitening. So với mốc này, ứng viên tăng 0,937 [−1,725, 3,825] điểm. So với B1 bằng 68,803, chênh lệch là +1,523 [−2,626, 6,439]. Hai mốc chỉ dùng đối chiếu sau khi chấm. Khoảng 95% tính bằng 5.000 lần lấy mẫu lại ghép cặp theo 25 lớp. Ext‑1 là tập phát triển.

## Tách đóng góp ở cả hai thứ tự

Với điểm $v_{ij}$ của một truy vấn, trung bình hai thứ tự thêm đường cho phân bổ sau.

$$
D=\tfrac12[(v_{10}-v_{00})+(v_{11}-v_{01})]\\
C=\tfrac12[(v_{01}-v_{00})+(v_{11}-v_{10})]\\
D+C=v_{11}-v_{00}.
$$

| Đóng góp vào mAP | Phía sketch | Phía photo | Sketch trừ photo |
|---|---:|---:|---:|
| D trực tiếp | +0,713 [−0,230, +1,766] | −1,013 [−1,806, −0,279] | **+1,725 [+0,286, +3,247]** |
| C qua MLP | +0,566 [−0,984, +2,473] | +0,013 [−1,486, +1,174] | +0,553 [−1,658, +3,391] |

[Phân bổ chi tiết](paths-contributions.csv). Sáu khoảng mAP đồng thời ở mức 95% với Bonferroni và 50.000 lần bootstrap cụm lớp, seed 42. Chênh lệch tác động giữa hai miền ở đường trực tiếp có bằng chứng rõ. Tác động riêng phía sketch còn bất định. Không thể kết luận đường qua MLP vô dụng. Phân bổ này chia đều tương tác khi đổi thứ tự. P@100 và top 10 ảnh nguồn là chỉ số mô tả.

[Kiểm tra đại số](paths-features.csv) cho thấy chuẩn trung bình của $U_{11}-U_{01}-U_{10}+U_{00}$ dưới 0,000005 ở hai miền. Sau đầu đọc phi tuyến, chuẩn sai khác tương ứng là 0,0579 ở sketch và 0,0676 ở photo. Tương tác trên AP tương ứng là +0,257 và −0,309 điểm. Các cấu hình 00 và 11 tái lập các đầu mút [thử nghiệm 16](bypass-results.md) ở cả hai miền.

## Khi hai miền ưu tiên hai photo sai theo thứ tự khác nhau

[Đặt kế hoạch phân tích bổ sung](paths-geometry-protocol.md) sau khi biết điểm ứng viên, trước khi đo hình học từng đường. Dùng hai nửa tách biệt theo chỉ số nguồn, mỗi nửa có 50 nguồn mỗi lớp. L là chênh lệch độ tương đồng cùng lớp và khác lớp khi so chéo nguồn. Chia L cho trung bình nhân của hai biên nội miền S và P để đo mức khớp tương đối.

H đo phần bất đồng phụ thuộc lớp truy vấn. Với mỗi cặp trong 62.261 cặp photo sai cùng lớp đã ghép theo chuẩn vector và lượng cạnh, tính chênh lệch ưu tiên hai photo khi truy vấn bằng sketch và khi dùng ảnh nguồn. Trừ trung bình trên 24 lớp truy vấn còn lại, rồi lấy tích giữa hai nửa nguồn. Xem [cách tách thiên lệch chung](individual.md). Khi đổi cách mã hóa photo, cả ảnh nguồn tham chiếu và gallery đều dùng cách đó. Phép đo này dùng nhãn riêng cho phân tích sau chấm.

| Chênh lệch đóng góp giữa sketch và photo | Trực tiếp | Qua MLP |
|---|---:|---:|
| L | +0,02041 [+0,01556, +0,02608] | +0,01529 [+0,00711, +0,02317] |
| $L/\sqrt{SP}$ | +0,03180 [+0,02243, +0,04187] | +0,01556 [−0,00141, +0,03309] |
| $10^6 H$ | −78,04 [−108,43, −54,97] | −28,25 [−65,06, +6,48] |

[Bốn trạng thái mỗi miền](paths-geometry.csv) · [Sáu khoảng đồng thời của phân tích bổ sung](paths-geometry-effects.csv). Ở đường trực tiếp, thay đổi tương đối có cùng chiều với lợi ích trên mAP cả về độ khớp cao hơn và bất đồng thấp hơn. Phần qua MLP chỉ có bằng chứng rõ ở L. Các phép đo chung biến thiên cùng nhau chưa xác định quan hệ nhân quả giữa H và AP.

**Vì sao không chọn theo biên trung bình?** Ở photo 00, L là 0,3689 và độ khớp tương đối là 0,8017. Ở photo 01, cả hai giảm xuống 0,3520 và 0,7950 dù mAP điểm tăng nhẹ. Biên trung bình không cho biết photo sai nào đứng trước nhiều ảnh đúng ở đầu bảng xếp hạng. Chênh lệch mAP giữa hai cấu hình cũng chưa chắc chắn.

## Đóng góp và giới hạn

[Gandelsman và cộng sự](https://arxiv.org/abs/2406.04341) truy vết ảnh hưởng của neuron qua attention ở các khối sau. [PaLM](https://arxiv.org/abs/2204.02311) có cấu trúc attention và MLP song song. Ở đây phép thử SBIR tách hai cách attention tác động trong cùng block, theo từng miền, với đối chứng giữ nguyên đầu vào MLP. Kết quả có giá trị chẩn đoán cho CLIP ViT‑B/32 và đầu đọc này. Chưa có bằng chứng đủ mạnh để nhận đây là một phương pháp mới đáng công bố. Chưa xác định phần gây hại mang thông tin về nền, chất liệu hay ngữ nghĩa nào. Không dò hệ số, đổi tầng hoặc chuyển sang dùng cấu hình đối chứng.
