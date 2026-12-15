# Một vùng khớp nét vẽ có giải thích đúng cặp từ không?

**Kết quả chính.** [Xoay quanh mặt phẳng của hai đầu ra](plane.md) cho thấy phần ngoài mặt phẳng đóng góp gần 74% lợi thế khớp đúng bản vẽ. Tuy nhiên, ba bản đồ vị trí không cần biết tên từ đã giải thích **76,8% / 79,9%** lợi thế của chính phần ngoài mặt phẳng. Phần dư vẫn khớp bản vẽ thật nhưng phân biệt yếu giữa cặp từ của photo này và cặp từ của photo khác cùng lớp.

![Đối chiếu độ khớp với bản vẽ và kết quả đổi cặp từ](specificity.png)

## Hai không gian trực giao khác nhau

E có 49 hàng patch và 512 cột đặc trưng. P là phép chiếu trong 512 chiều lên hai vector toàn ảnh u₀, u₁. Ký hiệu w là 100 lần hiệu vector text của hai từ đang cạnh tranh. Đặt X = E(I − P). Câu hỏi là liệu Xw có tập trung ở những vị trí đã biết trước khi đọc tên từ không.

Xét bốn bản đồ trên 49 vị trí gồm bản đồ hằng, p là tỷ lệ độ lớn các đóng góp, Ed và Em theo hướng hiệu và tổng chuẩn hóa của u₁ và u₀. Gọi H là ma trận 49 × 4 này và S là phép chiếu trực giao lên các cột của H. Vì tổng hàng E bằng 0, sau khi trừ trung bình chỉ cần nhiều nhất ba hướng vị trí. Phân rã đúng từng ảnh, từng từ,

```text
Xw = SXw + (I − S)Xw
```

Phần SXw nằm trong không gian vị trí tạo **không cần tên từ**, nhưng các hệ số của từng hướng vẫn phụ thuộc w. Không thể thay SXw bằng một bản đồ duy nhất cho mọi từ rồi coi đó là phép tính tương đương. Tỷ lệ 76,8% / 79,9% nói về đóng góp vào hiệu khớp bản vẽ thật với bản vẽ đối chứng, không phải tỷ lệ phương sai.

### Một đối chứng còn giữ toàn bộ hình học giữa patch

Bỏ thẳng SXw có thể làm thay đổi tích vô hướng giữa 49 vector nếu áp dụng thao tác đó lên E. Để đổi dấu một phần của Xw mà giữ thêm hình học, tạo phép chiếu F trong 512 chiều lên hai đầu mút và ba vector Eᵀp, EᵀEd, EᵀEm. Dùng phép biến đổi R = 2F − I. Đây là một phép trực giao, không cần giả định số chiều bị đảo dấu là chẵn.

Đặt U = E(I − F). Khi đó HᵀU = 0 vì EᵀH nằm trong F, đồng thời UP = 0 và SU = 0. Trong U không còn phần nào có thể thay đổi các tích vô hướng với bốn bản đồ đã chọn. Cho áp dụng cùng R vào mọi đóng góp patch, ta có

```text
E R w = E w − 2 U w
```

Từng độ dài patch, mọi tích vô hướng giữa các đóng góp, u₀, u₁ và mọi logit text toàn ảnh giữ nguyên. Ma trận 49 × 512 có thể mang cùng một hướng đặc trưng ở nhiều vị trí. Do đó Uw chỉ là một phần của (I − S)Xw. Đây là cách thực hiện đối chứng trong không gian đặc trưng có thêm ràng buộc. Phép chiếu và độ tự do ở phần bù có tiền lệ trong [On Identifiability in Transformers](https://arxiv.org/pdf/1908.04211) và [INLP](https://arxiv.org/pdf/2004.07667). Không học bộ phân loại phụ. Chưa khẳng định một can thiệp ở pixel có thể tạo cùng thay đổi.

## Đổi cặp từ của hai photo cùng lớp

Dùng các bản vẽ có photo nguồn đổi từ. Với bản vẽ i, gọi sᵢ là bản đồ tương phản và cᵢ là nó trừ trung bình của mọi bản vẽ khác nguồn cùng lớp. Giữ nguyên cᵢ và chính photo i. Với Uᵢ như trên, so sánh hai cách gán bằng biên

```text
Mᵢⱼ = (cᵢᵀUᵢ − cⱼᵀUⱼ)(wᵢ − wⱼ) / 2
```

Nếu M dương, tổng điểm khi dùng mỗi cặp từ với đúng photo của nó vượt tổng điểm khi tráo. Thay U bằng X hoặc (I − S)X để đo cùng phép thử ở hai mức khác. Tính trên 2.523.954 / 2.233.472 cặp bản vẽ có thứ tự khác nguồn, cùng lớp, đều đổi từ. Hai nguồn có thể chuyển giữa cùng hai từ. Khi đó biên bằng 0 và nhận nửa điểm. Không dùng nhãn hoặc các bản vẽ khác trong descriptor. Phép thử ghép có biết quan hệ nguồn này được tính sau khi chấm và chỉ dùng để phân tích.

| Thành phần | Khớp bản vẽ thật trừ đối chứng | Biên ghép M | Ghép đúng (%) |
|---|---:|---:|---:|
| Xw ngoài mặt phẳng | 0,909 / 0,941 | +0,171 / +0,248 | 56,17 / 56,55 |
| SXw trong không gian vị trí | 0,698 / 0,751 | +0,188 / +0,223 | — |
| (I − S)Xw còn lại | 0,211 / 0,189 | −0,017 / +0,025 | 51,75 / 51,04 |
| Uw có thêm ràng buộc | 0,094 / 0,085 | −0,009 / +0,010 | 51,14 / 50,69 |

Cột đầu tính trung bình theo bản vẽ. Hai cột sau theo cặp, có trọng số khác. Biên M cho SXw được suy ra bằng hiệu hai biên tuyến tính trên cùng các cặp, không thể suy tỷ lệ ghép đúng bằng phép trừ này.

**Dự đoán 1 đạt.** Lợi thế của SXw trừ nửa lợi thế Xw là +0,243 [0,143, 0,360] / +0,281 [0,169, 0,407]. Biên ghép của SXw có khoảng 95% [0,097, 0,275] / [0,145, 0,324]. Khi tách phần này khỏi Xw, tỷ lệ ghép đúng giảm 4,42 [2,16, 6,55] / 5,50 [3,10, 7,55] điểm phần trăm.

**Dự đoán 2 chỉ đạt phần khớp vị trí.** Lợi thế của Uw so với bản vẽ khác nguồn là +0,094 [0,043, 0,139] / +0,085 [0,033, 0,143]. Nhưng biên ghép đúng từ có hai dấu khác nhau. Khoảng 95% của tỷ lệ ghép đúng từ là [49,24, 52,98] / [48,54, 53,30]. Cả hai chứa 50%.

**Dự đoán 3 đúng về dấu, chưa chắc chắn ở Ext-1.** Dùng Ew thay cho bản đồ sau đảo dấu Uw làm tỷ lệ thắng ảnh nguồn trong lớp tăng 0,91 [−0,99, 2,56] / 2,14 [0,20, 4,13] điểm phần trăm. So với Ew − Uw, dùng Ew lại cho −0,98 / −0,51 điểm, cả hai khoảng chứa 0. Biết thành phần nào có liên hệ với vị trí chưa đủ để quyết định cách đưa nó vào truy hồi.

### Độ nhạy

Chỉ xét cặp có hai chuyển đổi từ khác nhau, còn 2.069.012 / 1.806.924 cặp. Tỷ lệ ghép đúng của Xw là 57,53% / 58,09%, của Uw là 51,40% / 50,85%. Phép lọc này chỉ thay phép tổng hợp chẩn đoán. Không loại photo hay từ khỏi hệ thống.

Cho mỗi nguồn cùng trọng số ở phía bản vẽ đang xét, giữ cách lấy đối chứng, tỷ lệ đóng góp của SXw là 76,1% / 77,8%. Cho mỗi lớp cùng trọng số là 74,7% / 75,5%. Khi tính đều các lớp, biên ghép của (I − S)Xw tăng lên +0,057 / +0,115 và tỷ lệ ghép đúng là 53,62% / 53,92%, hai khoảng tỷ lệ đều trên 50%. Vậy bằng chứng có thể rõ hơn ở một số lớp ít cặp. Không đủ cơ sở khẳng định phần dư mất mọi thông tin về từ.

## Tái lập

Toàn bộ dữ liệu, hai split, giữ ảnh trùng và cách tính khoảng 95% như [phép đo đầu tiên](README.md). Phép chiếu QR dùng float64. Đối chứng ghép lưu tạm ma trận của mỗi photo ở float32 trên GPU rồi tính lại ở float64. Biên so với phép tính trực tiếp có sai số cực đại dưới 0,000041. Không xuất embedding hay ảnh đầu vào. Không chấm TU.

[Mã tách không gian](../../../tf_sbir/word_switch_spatial.py) · [Thiết kế](../../../experiments/sketched_word_switch/spatial.py) · [Ext-1](results/spatial-sketchy_1.json) · [Ext-2](results/spatial-sketchy_2.json)

```powershell
python -m pytest tests/test_word_switch_spatial.py -q
python -m experiments.sketched_word_switch.verify_spatial
python -m experiments.sketched_word_switch.sensitivity
python -m experiments.sketched_word_switch.figure
```
