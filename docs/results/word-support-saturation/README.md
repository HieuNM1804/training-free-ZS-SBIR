# Tăng cùng một logit ở mọi vị trí có thể giả lập bằng chứng phân tán

Một từ được điểm lớn trên nhiều patch có thể phản ánh các chi tiết bổ sung nhau, hoặc chỉ phản ánh một độ lệch chung của bộ đọc từ. Kiểm tra trên hai split Sketchy cho thấy thước đo hỗ trợ của [phương pháp cục bộ](../local-lexical-agreement/README.md) trộn hai yếu tố này. Cách loại thành phần bão hòa có tính bất biến mong muốn nhưng làm giảm mAP.

## Hai mệnh đề có thể kiểm tra trực tiếp

Gọi a là phân bố trên các vị trí, zᵢ là chênh lệch logit giữa từ đang xét và log tổng mũ của tất cả từ khác ở vị trí i, và pᵢ = sigmoid(zᵢ + b). Đại lượng b cộng vào cùng một từ ở mọi vị trí, không thay vector ảnh, các từ khác hay sự chênh lệch zᵢ − zⱼ. Đặt A = Eₐ √p / √Eₐ p.

1. Với q₁ ∝ a p và q½ ∝ a √p, ta có ∂ log A / ∂b = (E_{q₁} p − E_{q½} p) / 2 ≥ 0. Lấy đạo hàm từng phần của log A và dùng ∂p/∂b = p(1−p) cho đẳng thức. Bất đẳng thức theo hiệp phương sai không âm giữa p và √p dưới q½. Bất đẳng thức nghiêm khi p biến thiên trên các vị trí có xác suất dương.
2. Thay p bằng tỷ số p/(1−p) = exp(zᵢ + b) trong A, hệ số exp(b/2) triệt tiêu. Hệ số mới bằng giới hạn A khi b tiến về âm vô cùng, luôn nhỏ hơn hoặc bằng A đang quan sát. Phát biểu chỉ áp dụng cho hỗ trợ của chính từ được đổi logit, không đảm bảo mọi từ khác hay cả thứ hạng bất biến.

Kiểm tra công thức loại trừ trực tiếp trên từ đứng đầu khi tăng logit thêm log(2) và kiểm tra đạo hàm bằng sai phân trung tâm. Sai số lớn nhất trong phép kiểm tra lấy mẫu là 1,38 × 10⁻¹⁰. Trên mọi từ và sketch không ghi nhận vi phạm dấu và bất đẳng thức. Trọng số được tính trong miền log, kể cả trường hợp softmax float32 làm tròn về 1. [Công thức](../../../tf_sbir/word_support_saturation.py) · [Kiểm thử](../../../tests/test_word_support_saturation.py)

## Khử bão hòa có giúp truy hồi không?

| Cấu hình đồng nhất trong từng cột | Ext-1 | Ext-2 |
|---|---:|---:|
| B1 k = 601 nhân đồng thuận từ gốc | 74,322 | 71,549 |
| Thêm A cho sketch | 74,020 | 71,049 |
| Thêm hệ số bất biến cho sketch | 73,907 | 70,786 |
| Phản chiếu cùng B1 và nhánh ảnh–ảnh | 76,104 | 75,256 |
| Như trên và thêm A | 76,348 | 75,121 |
| Thay A bằng hệ số bất biến | 76,261 | 75,065 |
| Tráo phần hiệu chỉnh giữa các từ | 76,328 | 75,121 |

Ở phương pháp đầy đủ, hiệu chỉnh đổi từ đầu của 997 / 960 sketch. Đạo hàm trung bình trên các từ bị thay là 0,0732 / 0,0753, so với 0,0366 / 0,0397 trên các từ thay vào. Kết quả này có điều kiện theo việc đổi từ. Nó cho thấy phép can thiệp tác động mạnh đến các từ nhạy với thiên lệch. Nó chưa chứng minh các từ ấy sai. Chênh mAP với hệ số A là −0,088 [−0,187, 0,005] và −0,056 [−0,242, 0,129]. Không chọn để chuyển bộ.

[Phân tích thiên lệch sau hiệu chỉnh modality gap, mục 4 và 5.4](https://arxiv.org/html/2609.01103v1) đo thiên lệch cộng theo lớp và sự tập trung dự đoán. Phân tích ở đây xét tác động gián tiếp của một độ lệch cộng lên thước đo hỗ trợ vốn được dùng để kiểm tra độ ổn định qua vị trí. Tính đơn điệu là kết quả đại số cho cơ chế cụ thể, chưa phải bằng chứng cho một cải tiến truy hồi có thể chuyển bộ.

Dùng OpenAI CLIP ViT-B/32 đóng băng, hai T4, seed 42 và đủ mọi dòng Sketchy. Lần chạy không điều chỉnh k hoặc β. [Mã](../../../experiments/word_support_saturation/study.py) · [Ext-1](results/saturation-sketchy_1.json) · [Ext-2](results/saturation-sketchy_2.json)
