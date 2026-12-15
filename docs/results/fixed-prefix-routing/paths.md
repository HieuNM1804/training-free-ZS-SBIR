# Nội dung của câu mở đầu đi vào điểm truy hồi bằng đường nào?

[Kiểm tra bảng cũ và cặp câu đã quy định](README.md) dẫn tới hai câu hỏi. Khác biệt giữa hai mô tả đi vào vector danh từ từ đâu? Phần nào đổi xếp hạng khi giữ nguyên hoàn toàn bộ mã hóa ảnh?

## Giả thuyết và đối chiếu nghiên cứu

Trong [CLIP](https://arxiv.org/pdf/2103.00020), encoder văn bản dùng mặt nạ nhân quả và lấy trạng thái cuối câu để chiếu ra không gian chung. [Kobayashi và cộng sự](https://aclanthology.org/2020.emnlp-main.574/) chỉ ra vai trò của độ lớn vector ngoài trọng số attention. [Kim và cộng sự](https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_Text_Embedding_is_Not_All_You_Need_Attention_Control_for_CVPR_2025_paper.pdf) khảo sát chú ý lớn vào token đầu trong CLIP khi xét quan hệ trong văn bản. [Decoupling Template Bias](https://arxiv.org/abs/2512.08606) kiểm tra độ giống giữa mẫu câu và ảnh bằng câu trống và đề xuất hiệu chỉnh trong học ít mẫu. Các kết quả ấy đặt ra khả năng một cụm từ giống nhau ở mọi danh từ vẫn làm sai thứ tự tên.

Nghiên cứu trước trong repository ở commit `4acb0ec8` đổi trạng thái token của riêng danh từ tại một lớp giữa hai câu. Ở đây mọi token từ vị trí 5 trở đi giống hệt nhau khi vào mạng. Tôi thay từng loại **cạnh từ tiền tố đến toàn bộ phần còn lại** xuyên suốt 12 block. Giữ 601 từ và một câu có sẵn ở mỗi miền. Không ghép kết quả nhiều prompt trong một điểm truy hồi. Đối chứng dùng trạng thái lai chỉ để xác định đường truyền ảnh hưởng tới đầu ra.

## Tách chính xác ba yếu tố

Tiền tố gồm token bắt đầu và bốn token của `a drawing of a` hoặc `a photo of the`. Vì mặt nạ nhân quả, trạng thái của cả năm vị trí ở mọi block độc lập với danh từ theo sau. Mỗi đầu attention của một vị trí sau tiền tố dùng query q của trạng thái đang xét. Đặt P là năm vị trí đầu và S là các vị trí nhìn thấy còn lại, kể cả chính vị trí đó.

```text
eⱼ = qᵀ kⱼ / √64
b = log Σ_{j∈P} exp(eⱼ)
r = softmax(e thuộc P)
(m, w) = softmax([b, e thuộc S])
y = m Σ_{j∈P} rⱼ vⱼ + Σ_{j∈S} wⱼ vⱼ
```

- **Tổng trọng số** chọn bộ key cung cấp b, quyết định cả tiền tố lấy bao nhiêu trọng số so với phần sau.
- **Phân bổ** chọn bộ key cung cấp r, quyết định chia trọng số đó cho năm vị trí thế nào.
- **Nội dung** chọn bộ value cung cấp v trong P.

Với mỗi bộ ba lựa chọn nhị phân, bắt đầu bằng cùng dãy token của phần sau. Sau từng block, tính lại toàn bộ trạng thái phía sau bằng kết quả của lần can thiệp đó. Key và value của phần sau, query, residual và MLP luôn theo chính đường chạy. Vì vậy các thay đổi lan truyền qua các lớp sau. Hai góc đồng nhất phải khớp hai lần chạy CLIP thật. Sai số L2 lớn nhất giữa tính trực tiếp và CLIP gốc là 1,69 × 10⁻⁶, giữa phân rã và tính trực tiếp là 1,33 × 10⁻⁶.

Có đủ tám góc để đo cả hiệu ứng đơn lẫn tương tác. Tính đóng góp Shapley bằng cách lấy trung bình theo sáu thứ tự đổi. Phân bổ này chia đều phần tương tác giữa các yếu tố tham gia, không phải phân rã nhân quả duy nhất. Khó khăn khi gán toàn bộ hiệu ứng trung gian cho một thành phần riêng lẻ cũng được phân tích trong [The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510).

## Phần thay đổi nào có thể vào xác suất từ?

Gọi Δₜ là vector photo trừ vector drawing của tên t sau chuẩn hóa. Tách thành trung bình trên 601 tên và phần dư từng tên. Với từng thành phần i, tỷ lệ có dấu là tổng tích vô hướng giữa đóng góp Shapley của i và Δ tương ứng, chia cho tổng bình phương độ dài của Δ. Tổng ba cột bằng 100% trước làm tròn. Giá trị âm nghĩa là góp phần ngược hướng thay đổi tổng.

| Khác biệt sau block 12 | Phần năng lượng | Tổng trọng số | Phân bổ | Nội dung |
|---|---:|---:|---:|---:|
| Toàn bộ | 100% | −0,35% | 7,85% | 92,51% |
| Trung bình từ điển | 78,27% | −1,41% | 6,86% | 94,55% |
| Phần dư theo tên | 21,73% | 3,46% | 11,40% | 85,14% |

Trung bình thay đổi là một vector cộng chung vào mọi tên. Tích vô hướng của một ảnh với vector này cộng cùng hằng số vào mọi logit, triệt tiêu chính xác qua softmax. Tính chất này áp dụng cho logits trực tiếp từ vector từ đã chuẩn hóa. B1 có các bước xử lý hình học riêng.

Ở token cuối trong block 12, năm vị trí đầu nhận trung bình 70,84% / 71,44% attention tương ứng với drawing / photo. Mức cao đó không cho biết đóng góp của **thay đổi** tổng trọng số. Dự đoán nội dung chiếm hơn nửa thay đổi trung bình đúng. Hai dự đoán còn lại đều sai. Hai phần do key cộng lại chỉ 14,86% phần dư theo tên và tổng trọng số còn thấp hơn phân bổ. Đọc thử bằng cùng phép chiếu cuối tại 12 độ sâu cho tỷ lệ của nội dung trong phần dư khoảng 74–89%. Không chọn độ sâu theo điểm.

[Mã phân rã](../../../tf_sbir/fixed_prefix_routing.py) · [Thiết kế ghi trước](../../../experiments/fixed_prefix_routing/study.py) · [Kết quả không dùng ảnh](results/text.json)

## Phần nào đi vào thứ hạng?

Chấm cả hai split Sketchy với cùng đặc trưng CLS ảnh gốc và 100 lần cosine với từng vector từ. Dùng tích vô hướng hai phân bố từ, tách riêng khỏi các bước hình học và bộ lọc patch. Vì logits được trừ trung bình theo tên trước khi đo độ lớn, ta có thể tính phần thay đổi còn có tác dụng sau softmax. Mỗi hàng tương ứng một miền ảnh. Đơn vị %. Hai số là Ext-1 / Ext-2.

| Ảnh | Năng lượng logit còn lại | Tổng trọng số | Phân bổ | Nội dung |
|---|---:|---:|---:|---:|
| Sketch | 7,78 / 7,24 | 6,74 / 6,47 | 19,45 / 19,83 | 73,81 / 73,70 |
| Photo | 6,23 / 6,65 | 3,87 / 3,46 | 7,27 / 8,32 | 88,86 / 88,22 |

Năng lượng còn lại là tổng bình phương thay đổi logit sau trừ trung bình chia cho tổng trước trừ. Ba cột sau là đóng góp có dấu vào phần còn lại. Các giá trị này khác phân rã vector từ vì mỗi ảnh chiếu lên các hướng đó với độ mạnh khác nhau. Không có phép sửa logits nào được đưa vào chấm từ thống kê tập test.

Đặt D là câu drawing và P là câu photo của cặp quy định. Khởi đầu đảo vai (P cho sketch, D cho photo), sau đó chuyển từng yếu tố của hai nhánh cùng lúc về vai quy định. Đối chứng thêm hai điều kiện dùng cùng câu ở cả hai phía.

| Phân bố từ của sketch và photo | mAP Ext-1 / Ext-2 | Thắng ảnh cùng lớp, % | Trúng nguồn top 10 | Trượt |
|---|---:|---:|---:|---:|
| P, D | 71,383 / 68,237 | 56,135 / 56,679 | 158 / 285 | 1.928 / 1.480 |
| P, P | 71,350 / 68,316 | 58,476 / 57,898 | 223 / 305 | 1.805 / 1.308 |
| D, D | 74,536 / 71,379 | 57,303 / 57,844 | 203 / 315 | 1.443 / 1.148 |
| D, P | 74,587 / 71,589 | 58,988 / 58,181 | 248 / 306 | 1.416 / 1.072 |
| Chỉ trả value về đúng vai | 74,399 / 72,339 | 59,454 / 58,410 | 256 / 322 | 1.439 / 1.104 |

| Đóng góp thay đổi mAP khi trả từng phần về đúng vai | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng trọng số | +0,179 [−0,028, 0,397] | +0,225 [−0,257, 0,621] |
| Phân bổ | +0,242 [−0,463, 1,013] | −0,247 [−1,303, 0,897] |
| Nội dung | +2,783 [0,675, 5,191] | +3,374 [−0,438, 7,219] |
| Cả ba | +3,204 [0,640, 6,109] | +3,353 [−0,665, 7,494] |

Cả ba dự đoán về chiều ở bước chấm ảnh đều đạt. Nội dung chiếm hơn nửa thay đổi logit hữu dụng ở hai miền. Dùng đúng vai thắng đảo vai về cả mAP và tỷ lệ thắng trong lớp. Phần đóng góp mAP của value lớn hơn hai phần do key cộng lại. Tuy nhiên, so với dùng D chung cho cả hai phía thì đúng vai chỉ hơn 0,051 [−0,808, 1,112] / 0,211 [−2,143, 2,715] điểm mAP. Vì vậy chưa có bằng chứng cần hai prompt khác nhau để đạt mức này. Việc thay P bằng D ở sketch giải thích phần lớn mức tăng từ đảo vai.

Kết quả không cộng tuyến tính theo các lượt đổi riêng. Từ góc đảo vai, chỉ đổi value tăng 3,016 / 4,103 điểm. Tương tác cặp giữa phân bổ và nội dung là −0,604 / −0,875, tương tác bậc ba +0,133 / +0,327. Tách riêng một yếu tố có thể cho ước lượng khác đáng kể với trung bình sáu thứ tự.

Cuối cùng, chuyển từ đúng [bảng cũ](README.md) sang cặp quy định ở đầu đọc CLS trùng từ cho +0,363 / +0,435 điểm mAP. Theo trung bình hai thứ tự thay phía sketch đóng góp +0,146 / +0,266, phía photo đóng góp +0,217 / +0,169. Không chuyển các điều kiện lai sang TU. Đây là những phép phân tích trên CLIP và bộ dữ liệu hiện có, chưa xác lập tác động của việc đổi miền ảnh nói chung.

[Mã chấm và giả thuyết](../../../experiments/fixed_prefix_routing/roles.py) · [Ext-1](results/role-sketchy_1.json) · [Ext-2](results/role-sketchy_2.json) · [Kiểm tra tương tác](../../../experiments/fixed_prefix_routing/verify_roles.py)

```text
python -m experiments.fixed_prefix_routing.roles sketchy_1 1e84ef96dfc6ad4290bd999a4bb21b26ba7a9b8a
python -m experiments.fixed_prefix_routing.roles sketchy_2 1e84ef96dfc6ad4290bd999a4bb21b26ba7a9b8a
```
