# Cùng một CLIP, tại sao mAP thị giác thay đổi khi dời gốc tọa độ?

Giữ cố định checkpoint và mọi ảnh. Hai biểu thức đại số của cùng lớp attention tạo cùng Q, K, V, nhưng đầu đọc phụ cho mAP thị giác cách nhau 0,218 / 0,749 điểm trên pilot. Đây là vấn đề của phép tách thông điệp patch. Đầu ra gốc của CLIP không có thay đổi đó.

## Phép kiểm tra

Gọi zᵢ là đầu ra của ln₁ tại block cuối, β là bias của lớp này. Với t bất kỳ, thay zᵢ bằng zᵢ + t và bias của mỗi phép chiếu tuyến tính bằng b − Wt. Khi đó W(zᵢ + t) + (b − Wt) = Wzᵢ + b. Q, K, V không đổi cho mọi token. Chỉ tính biểu thức tương đương trong phép đo, không sửa trọng số trong mô hình. Dùng t = −β để chuyển toàn bộ độ lệch LayerNorm vào các phép chiếu và t = +β làm đối chứng đối xứng.

[Đầu đọc cố định](../static-patch-read/README.md) dùng 12 phân bố attention trên 49 patch, mỗi head có tổng trọng số bằng 1. Nó lấy riêng phần tuyến tính Wᵥzᵢ của value. Đặt L là phép trừ trung bình kênh, nhân gain ln_post và chiếu thị giác. Với O là trọng số đầu ra attention, thông điệp thô y của mọi ảnh cùng dịch một lượng b(t) = LOWᵥt. Hai phía dùng cùng biến đổi, nhưng việc chuẩn hóa từng vector về mặt cầu phụ thuộc gốc đã chọn.

**Cách sửa thứ nhất.** Gọi N là chuẩn hóa L2. Đầu đọc ban đầu tính N(W[N(y) − μ]), với μ và W là trung bình và ma trận làm trắng có chính quy hóa trên 4.096 photo seen không nhãn đã chuẩn hóa. Thử N(Wᵣ[y − μᵣ]), tính cả hai thống kê trên y thô của cùng bộ mốc. Vì y và μᵣ cùng dịch b(t), hiệp phương sai và kết quả không đổi. Mỗi điều kiện tính lại thống kê trên mốc tương ứng, kể cả đối chứng. Giữ nguyên các nhánh khác, gồm cả đóng góp patch trên đường từ vựng. Đây là bất biến của riêng phép đọc V.

| Đọc V | mAP thị giác Ext-1 / Ext-2 | mAP kết hợp | Truy vấn kết hợp có P bằng 0 |
|---|---:|---:|---:|
| Gốc | 69,718 / 68,455 | 77,124 / 76,355 | 58 / 35 |
| t = −β | 69,654 / 68,134 | 77,111 / 76,327 | 57 / 35 |
| t = +β | 69,872 / 68,883 | 77,171 / 76,377 | 58 / 34 |
| Làm trắng trước chuẩn hóa L2, cả ba gốc | 69,627 / 68,191 | 77,119 / 76,293 | 57 / 35 |

Trong các kiểm tra số học double, sai khác QKV lớn nhất 5,4 × 10⁻¹⁵, sai khác trọng số dưới 1,1 × 10⁻¹⁵, sai khác công thức dịch thông điệp dưới 5 × 10⁻¹⁶. Độ dài vector dịch là 0,8004. Sau khi làm trắng trước, sai khác lớn nhất giữa các **điểm** dưới 3,6 × 10⁻⁷, đủ để đổi thứ tự một số cặp rất sát nhau ở float32. Trên Ext-2, đối chứng −β làm mAP thị giác thay đổi −0,320 [−0,477, −0,161] điểm so với gốc, đối chứng +β là +0,429 [0,208, 0,654].

Phương án làm trắng trước giảm mAP thị giác 0,092 / 0,263 và mAP kết hợp 0,005 / 0,062 điểm. Dù đạt tính bất biến, nó trượt tiêu chí tăng mAP trung bình ở cả hai phép đo. Không chọn hướng +β theo điểm quan sát được. [Kế hoạch](../../../experiments/value_origin_invariance/study.py) · [Mã](../../../tf_sbir/value_origin_invariance.py) · [Ext-1](results/origins-pilot-sketchy_1.json) · [Ext-2](results/origins-pilot-sketchy_2.json)

## Thành phần nào làm thay đổi xếp hạng?

Với một trong ba gốc, đặt x = y + b(t), r = ‖x‖, v = x/r. Dấu gạch ngang biểu thị trung bình trên bộ mốc seen. Sau khi nhân với số dương r trước lần chuẩn hóa cuối, biểu thức của hệ thống ban đầu là

```text
N(W(v − v̄)) = N(W[(y − ȳ) + (x̄ − r̄v̄) + (r̄ − r)v̄]).
```

Ba thay đổi so với bản làm trắng trước là thêm hiệp phương sai giữa độ dài và hướng của bộ mốc, thêm một số hạng phụ thuộc độ dài từng ảnh, và thay Wᵣ bằng W. Chúng có thể tác động ngược nhau. Đo từng thay đổi theo cả sáu thứ tự, lấy trung bình rồi trừ kết quả hai gốc. Có 22 điều kiện riêng vì cùng một mốc kịch bản ban đầu được dùng ba lần. Không gộp điểm các điều kiện để xếp hạng.

| Đóng góp vào chênh mAP thị giác giữa +β và −β | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Hiệp phương sai chung | −0,017 [−0,027, −0,005] | −0,034 [−0,048, −0,022] |
| Độ dài từng ảnh | +0,429 [−0,001, 0,858] | +1,300 [0,700, 1,985] |
| Ma trận làm trắng | −0,194 [−0,478, 0,068] | −0,518 [−0,959, −0,107] |
| Tổng | +0,218 [−0,036, 0,451] | +0,749 [0,408, 1,081] |

Độ dài từng ảnh có đóng góp tuyệt đối lớn nhất trên cả hai split theo cách phân rã đã chọn. Khoảng 95% trên Ext-1 của số hạng này chứa 0. Tác dụng ròng lên mAP kết hợp nhỏ hơn, +0,059 [−0,032, 0,157] / +0,050 [−0,053, 0,156]. Phép dời gốc không làm thay đổi khoảng cách Euclid giữa mọi cặp thông điệp thô. Việc kéo dài ngắn từng vector trước khi trừ trung bình mới làm thay đổi hướng dùng để truy hồi.

[Phân rã](../../../tf_sbir/value_origin_factors.py) · [Ext-1](results/factors-pilot-sketchy_1.json) · [Ext-2](results/factors-pilot-sketchy_2.json)

## Lợi ích của query cố định có tồn tại khi bỏ sự phụ thuộc này?

**Cách sửa thứ hai.** Dùng toàn bộ cập nhật affine của attention trên 49 patch, gồm cả bias bᵥ của value và bₒ của phép chiếu đầu ra. Thông điệp thành y + L(Obᵥ + bₒ). Dịch chuyển của phần tuyến tính do β và phần bù đi vào bias triệt tiêu. Đây là thông điệp trước residual và MLP của CLS. Kiểm tra trực tiếp khi cộng bias vào từng value trước khi gộp cho sai khác dưới 5 × 10⁻¹⁶ trong double.

Giữ tất cả photo ở đầu đọc cố định và dùng chuẩn hóa mốc tương ứng của từng hàng. Chỉ thay query ở sketch. Cả hai query đều dùng cùng key, value, có tổng trọng số bằng 1 trên 49 patch và bỏ tự chú ý CLS.

| mAP thị giác với query cố định trừ query cuối | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Đầu đọc gốc | +1,708 [0,682, 2,734] | +2,502 [0,767, 4,842] |
| t = −β | +2,023 [0,938, 3,107] | +3,271 [1,475, 5,537] |
| t = +β | +1,325 [0,372, 2,248] | +1,831 [0,168, 4,166] |
| Làm trắng trước chuẩn hóa L2 | +1,967 [0,957, 2,992] | +2,784 [1,037, 5,040] |
| Cập nhật affine đầy đủ | +1,610 [0,597, 2,603] | +2,892 [1,217, 5,040] |

Khi dời gốc từ −β sang +β, lợi ích của query cố định thay đổi −0,697 [−1,118, −0,274] / −1,440 [−1,970, −0,935]. **Chiều tác dụng ổn định trong năm điều kiện, độ lớn phụ thuộc cách đọc.** Các thử nghiệm chưa bao quát mọi cách tham số hóa tương đương.

Cập nhật đầy đủ với query cố định cho mAP thị giác 69,718 / 68,290, mAP kết hợp 77,135 / 76,293. Chênh mAP kết hợp so với bộ lọc cố định cũ là +0,011 [−0,028, 0,053] / −0,061 [−0,140, −0,001]. Có 57 / 34 truy vấn có P bằng 0. Cách sửa này cũng trượt điều kiện tăng trung bình. Cả hai dừng trước TU.

[Kiểm tra đại số](../../../tf_sbir/value_origin_message.py) · [Kế hoạch](../../../experiments/value_origin_invariance/message.py) · [Ext-1](results/message-pilot-sketchy_1.json) · [Ext-2](results/message-pilot-sketchy_2.json)

## Tiền lệ và giới hạn

[TransformerLens](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.weight_processing.html) đã có phép gộp bias LayerNorm và chuyển bias value sang đầu ra. [DecompX, mục 3 và phân tích bias](https://aclanthology.org/2023.acl-long.149.pdf) chỉ ra tầm quan trọng của phân bổ bias khi giải thích token. [One Geometry, Different Outcomes](https://arxiv.org/pdf/2609.36101) chỉ ra hiệu ứng của việc trừ tâm phụ thuộc cách dùng embedding. Ở đây câu hỏi hẹp hơn là mức tăng được quy cho query của sketch bền tới đâu khi hai biểu thức của cùng CLIP có cùng đầu ra, trên cùng bảng xếp hạng chuẩn. Chưa đủ cơ sở coi việc thay thứ tự chuẩn hóa là một phương pháp SBIR mạnh.

Thử nghiệm trên 800 / 672 sketch, 32 mỗi lớp và toàn bộ 17.100 / 12.552 photo kể cả bản trùng. Ext-1 dùng AP@all và P@100, Ext-2 dùng AP@200 và P@200. Seed 42, CLIP ViT-B/32 cố định trên Kaggle T4, không gradient hoặc tăng cường dữ liệu. Các khoảng là bootstrap ghép cặp 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử. Tất cả kết quả ở đây dùng dữ liệu phát triển.

```powershell
python -m pytest -q tests/test_value_origin_invariance.py
python -m experiments.value_origin_invariance.verify
python -m experiments.value_origin_invariance.verify_factors
python -m experiments.value_origin_invariance.verify_message
```
