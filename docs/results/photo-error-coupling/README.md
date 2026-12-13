# Khi cùng một photo đạt điểm cao ở cả hai nhánh

Giữ nguyên một sketch, danh sách photo và mọi giá trị điểm của mỗi nhánh trong từng lớp. Chỉ đổi việc **hai điểm nào thuộc về cùng một photo**. Nếu chỉ phá liên kết giữa hai điểm trên các lớp sai, tỷ lệ có ít nhất một ảnh đúng trong top K tăng. Nếu phá liên kết trên lớp đúng, tỷ lệ này giảm nhiều hơn. Tráo trên cả hai phía làm giảm tỷ lệ thành công ở cả hai split.

[Thử nghiệm giảm đồng loạt trọng số từ](../lexical-miss-channel/README.md) đã cho thấy một hệ số trên mỗi sketch khó giải quyết các truy vấn trượt. Thí nghiệm này hỏi liệu các từ và hình ảnh của **cùng ứng viên** có kéo một số photo sai lên quá cao hay không.

## Đối chứng giữ nguyên điểm từng nhánh

Mỗi ứng viên i có điểm GᵢWᵢ. Wᵢ ≥ 0 là tích vô hướng hai phân bố 601 từ. Ở đối chứng đơn giản, G là cosine B1 k = 601, β = 30 và W dùng CLS gốc. Ở [phương pháp chính](../local-lexical-agreement/README.md), G là trung bình của cosine B1 đối ngẫu và cosine patch, nhân hệ số từ hiệp phương sai. W dùng phân bố sketch đối chiếu B1 trước khi gộp patch và phân bố photo sau phản chiếu. G có chứa thông tin text. Đây là kiểm tra sự phụ thuộc giữa hai **điểm**, chưa phải phép tách thông tin thị giác khỏi ngôn ngữ.

Với từng lớp photo c, chọn đều một hoán vị π của tất cả dòng trong c. Giữ Gᵢ và thay Wᵢ bằng Wπ(i). Mọi bản sao đều là một dòng riêng. Trong từng lớp, tập giá trị và số lần xuất hiện của G và W không đổi. Chỉ liên kết giữa hai giá trị trên cùng photo bị thay. Cố định lớp đúng khi tráo lớp sai và ngược lại. Nhãn chỉ xuất hiện ở bước phân tích sau khi có điểm. Phép hoán vị không dùng khi truy hồi.

K = 100 trên Ext-1 (14.179 sketch, 17.100 photo), K = 200 trên Ext-2 (12.694 sketch, 12.552 photo). Trượt nghĩa là có ít nhất K ảnh sai đạt điểm cao hơn nghiêm ngặt so với ảnh đúng tốt nhất. Định nghĩa này ưu tiên ảnh đúng khi hòa điểm ở ngưỡng. Khi chưa tráo, tập truy vấn trượt khớp từng dòng với các truy vấn có precision bằng 0 của bộ chấm chuẩn.

## Kết quả

Thay đổi tỷ lệ truy vấn có ít nhất một ảnh đúng trong top K, đơn vị điểm phần trăm. Dấu dương nghĩa là sau khi tráo có thêm truy vấn thành công. Hai phép tráo đơn tính kỳ vọng trên toàn bộ không gian hoán vị. Phép tráo cả hai phía lấy trung bình 16 lần, seed 42. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp sketch, giữ trọng số theo số truy vấn. Khoảng cho hàng mô phỏng có điều kiện theo 16 lần đã lấy.

| Điểm gốc | Thay liên kết G và W trên | Ext-1 | Ext-2 |
|---|---|---:|---:|
| W nhân B1 | Các lớp sai | +0,896 [0,576, 1,277] | +0,631 [0,423, 0,856] |
| W nhân B1 | Lớp đúng | −2,451 [−3,531, −1,535] | −3,061 [−4,476, −1,806] |
| W nhân B1 | Tất cả các lớp | −1,395 [−2,299, −0,688] | −2,004 [−3,237, −1,039] |
| Phương pháp chính | Các lớp sai | **+0,769 [0,535, 1,051]** | **+0,485 [0,265, 0,708]** |
| Phương pháp chính | Lớp đúng | **−1,845 [−2,630, −1,172]** | **−2,616 [−4,200, −1,297]** |
| Phương pháp chính | Tất cả các lớp | −0,967 [−1,668, −0,353] | −1,834 [−3,274, −0,643] |

Trước khi tráo, số ảnh sai đứng trước ảnh đúng đầu tiên nhiều hơn kỳ vọng khi tráo trong lớp sai **5,530 [3,559, 8,396] / 4,030 [2,887, 5,155]** ảnh trên mỗi truy vấn của phương pháp chính. Hiệu số dương ở 25/25 và 21/21 lớp. Với W nhân B1, hiệu số là 7,412 [4,460, 11,457] / 5,673 [4,055, 7,286]. Điều này không có nghĩa mọi lớp đều tăng tỷ lệ thành công tại K cố định. Số lớp tăng tỷ lệ đó ở phương pháp chính là 24/25 và 18/21.

| Phương pháp chính | Trượt ban đầu | Số trượt được sửa kỳ vọng | Số trượt mới kỳ vọng | Số trượt sau khi tráo kỳ vọng |
|---|---:|---:|---:|---:|
| Ext-1, các lớp sai | 1.151 | 110,38 | 1,38 | 1.042,00 |
| Ext-1, lớp đúng | 1.151 | 33,75 | 295,37 | 1.412,62 |
| Ext-2, các lớp sai | 726 | 61,74 | 0,20 | 664,47 |
| Ext-2, lớp đúng | 726 | 30,75 | 362,81 | 1.058,06 |

Khi chỉ tráo lớp sai, xác suất sửa một truy vấn trượt trung bình là 9,59% [7,33, 13,12] và 8,50% [5,35, 12,57]. Có 89 và 45 truy vấn trượt với xác suất sửa ít nhất 95%. Ngay cả đối chứng dùng nhãn này cũng thường giữ nguyên lỗi. Đây là giới hạn về phạm vi giải thích của thí nghiệm. Các con số không cho biết mức tăng mAP có thể đạt được.

[Ext-1, moment](results/coupling-sketchy_1.json) · [Ext-2, moment](results/coupling-sketchy_2.json) · [Ext-1, xác suất](results/law-sketchy_1.json) · [Ext-2, xác suất](results/law-sketchy_2.json) · [Ext-1, bốn đối chứng](results/factorial-sketchy_1.json) · [Ext-2, bốn đối chứng](results/factorial-sketchy_2.json)

## Tính xác suất trực tiếp

**Chỉ tráo lớp sai.** Giữ điểm ảnh đúng tốt nhất T. Trong một lớp sai có n dòng, đánh dấu ô (i,j) nếu GᵢWⱼ > T. X là số ô đánh dấu một hoán vị sử dụng. Vì W không âm, khi T ≥ 0, mỗi hàng chọn một đuôi trên của W hoặc rỗng. Khi T < 0, mỗi hàng chọn một đuôi dưới hoặc cả hàng. Do đó các tập cột lồng nhau. Sắp số ô của từng hàng tăng dần thành c₁,…,cₙ. Hai hàng i < j có đúng cᵢ cột chung. Đếm các cặp cột khác nhau cho hai hàng rồi cộng cho ta

~~~text
E[X]          = Σ cᵢ / n
E[X(X−1)]     = ((Σ cᵢ)² − Σ cᵢ² − 2 Σ (n−i)cᵢ) / (n(n−1))    nếu n > 1
Var[X]        = E[X(X−1)] + E[X] − E[X]²
~~~

Để lấy toàn bộ phân bố, dùng cách đếm quân xe trên bảng Ferrers. Các đẳng thức tổ hợp là kiến thức đã có. Xem [định lý phân tích đa thức quân xe](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v15i1r85/pdf/) và [Colmenarejo, Morales và Panova về số lần rơi vào ô đánh dấu](https://arxiv.org/pdf/2104.07599).

Đặt dᵢ = cᵢ − i + 1 và rⱼ là số cách đặt j quân xe không ăn nhau trên ô đánh dấu. Thêm m cột tự do. Đếm lần lượt theo hàng hoặc theo số quân đặt trên phần đánh dấu cho ∏(m+dᵢ) = Σ rⱼ (m)↓(n−j), trong đó (m)↓l là tích l số nguyên liên tiếp giảm từ m. Mỗi cách đặt j quân trên ô đánh dấu có (n−j)! hoán vị hoàn tất. Vì vậy Σ rⱼ(n−j)!uʲ = Σπ (1+u)^X(π). Nhân công thức thứ nhất với zᵐ, cộng theo m ≥ 0 và dùng công thức thứ hai cho

~~~text
E[z^(n−X)] = (1−z)^(n+1) Σ_{m≥0} z^m ∏ᵢ(m+dᵢ) / n!
~~~

Sau j thừa số, thêm d bằng toán tử z d/dz + d trên tổng lũy thừa. Trong hệ số theo số lần rơi vào ô đánh dấu, khối xác suất tại r ở lại r với hệ số (1+r−d)/(j+1), chuyển đến r+1 với hệ số (j−r+d)/(j+1). Dùng d không dương theo thứ tự giảm rồi d dương theo thứ tự tăng để tránh phép trừ giữa các số lớn. Mã kiểm tra các hệ số chuyển không âm trên miền còn xác suất. Tích chập các phân bố của từng lớp sai độc lập, chỉ giữ các hệ số bậc 0 đến K−1. Tổng của chúng là xác suất có ảnh đúng trong top K. Dùng số thực 64 bit. Cận dưới Cantelli tính từ hai moment là phép kiểm tra độc lập.

**Chỉ tráo lớp đúng.** Giữ điểm ảnh sai cao thứ K là U. Đánh dấu ô trong lớp đúng nếu GᵢWⱼ < U. Trượt khi tất cả các hàng được gán vào ô đánh dấu. Do các tập cột lồng nhau, xác suất trượt bằng ∏ᵢ max(0, cᵢ−i+1)/(n−i+1). Tính riêng từng truy vấn, không giả định các truy vấn độc lập.

## Giới hạn và kiểm tra

[Querybank Normalisation](https://arxiv.org/pdf/2112.12777) dùng một tập truy vấn để phát hiện ứng viên thường xuyên có điểm cao. Ở đây câu hỏi là liệu hai tín hiệu có cùng đạt điểm cao trên đúng một photo khi đã giữ cố định sketch, lớp photo và từng phân bố điểm hay không. Phép tráo cũng phá quan hệ có thật về kiểu dáng, vật thể con và bối cảnh trong cùng lớp. Kết quả chưa xác định đặc điểm nào của ảnh gây ra phụ thuộc. Cần một tín hiệu tính từ từng ảnh để phân biệt các tình huống này trước khi đề xuất thay đổi cách xếp hạng. Không dùng TU-Berlin trong phân tích này.

Khi kiểm tra số học, chạy lại riêng các truy vấn trượt làm thay đổi nhẹ điểm do kích thước lô. Kết quả lưu ở đây mã hóa lại toàn bộ sketch, dùng cùng lô 128 truy vấn như phép tính moment. Điểm ảnh đúng cao nhất khớp từng bit, kỳ vọng số ảnh sai lệch dưới 10⁻⁸. Hai phép tráo đơn được kiểm tra độc lập bằng mô phỏng. Sai lệch tuyệt đối lớn nhất của thay đổi tỷ lệ thành công là 0,117 điểm phần trăm. Kiểm tra vét cạn bao gồm mọi dạng bảng lồng nhau tới n = 6 và bài toán ba lớp có điểm âm, bằng nhau và bằng 0.

[Mã tính moment](../../../tf_sbir/photo_error_coupling.py) · [Phân bố](../../../tf_sbir/lexical_assignment_distribution.py) · [Hai đối chứng đơn](../../../experiments/photo_error_coupling/exact.py) · [Bốn đối chứng](../../../experiments/photo_error_coupling/factorial.py) · [Vét cạn](../../../tests/test_photo_assignment_contrast.py)

Kiểm tra tệp lưu trên CPU. Cài thêm NumPy và Numba cho phép thử tích hợp. Để chạy lại trên Kaggle, dùng cùng dữ liệu trung gian với [nghiên cứu phản chiếu](../layernorm-fiber/README.md), chạy ba module study, factorial và exact trong experiments.photo_error_coupling theo thứ tự đó, với đối số sketchy_1 hoặc sketchy_2.

~~~powershell
python -m experiments.photo_error_coupling.verify
python -m pytest -q tests/test_photo_error_coupling.py tests/test_lexical_assignment_distribution.py tests/test_photo_assignment_contrast.py
~~~
