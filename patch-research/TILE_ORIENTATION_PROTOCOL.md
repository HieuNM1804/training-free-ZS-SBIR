# Một tên do photo đề xuất có ủng hộ đúng hướng ghép nét không?

## Vì sao chọn phép thử này?

[Phân tích mới](INVERSION_TERMS_RESULTS.md) tìm thấy 5,12 / 3,88 điểm mAP mất khi tên đúng y nằm trong 32 từ đầu photo đúng, phía sketch không có y trong 32 từ đầu, cả ba ảnh chọn đúng nếu chỉ so hai tên, riêng hai tên đã xếp đúng hai photo. Cần kiểm định đề xuất từ photo dù hạng bên sketch thấp. [Tô thêm xám](FILL_BALANCE_RESULTS.md) hoặc [đổi độ tương phản](INK_STRENGTH_RESULTS.md) chưa tạo mức tăng lớn. [Chi tiết và bố trí](DIRECT_ARRANGEMENT_RESULTS.md) đều quan trọng. [Trừ trạng thái không có nét](INK_LIKELIHOOD_RESULTS.md) và [trừ ảnh hoán vị](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/7f80b80e/docs/results/patch-marginal-null/README.md) trước đây đã thử. Nếu kết quả ngang biến đổi đơn điệu của q, dừng hướng này.

## Cơ chế duy nhất

Dùng tám đối xứng hình vuông D4 gồm bốn góc quay bội 90 độ, có và không lật. Cùng một phép g được áp dụng bên trong từng patch 32 × 32, giữ ô ở vị trí cũ. Không nội suy. Mỗi ảnh có đúng lượng mực, histogram và tổng biến thiên ngang dọc nội bộ của từng patch. Nét nối giữa ô và hướng chi tiết so với khung có thể đổi. Gồm cả bản gốc. Đo số cạnh biên ô có mực hai phía theo ngưỡng 1/2 để kiểm tra mức phá kết nối. Không xem thay hướng cục bộ là can thiệp chỉ lên một yếu tố.

Cho g phân bố đều, q_g là phân bố từ của sketch biến đổi theo Q, p là phân bố B của một photo. Câu hỏi có điều kiện cho mỗi tên w là nếu thấy w thì bản gốc có được nhận ra trong tám bản không? Dùng xác suất mô hình q_0[w]/Σ_g q_g[w] rồi lấy kỳ vọng theo tên từ p. Không cần giả sử hai ảnh tự đề cử được cùng tên. Dùng toàn bộ 32.875 từ và hệ số 90, không hình hay tên lớp từ liên kết khác. Chuẩn hóa này loại một hệ số chung của một tên ở cả tám bản, cho phép tên hiếm có số đo cao. Có nguy cơ bão hòa, làm nền chứa nhiều từ yếu chi phối. Không diễn giải điểm là xác suất thật.

## Bác bỏ và giới hạn tính mới

Đối chứng đồng chi phí gồm biến đổi toàn hình, chỉ hoán vị địa chỉ ô theo D4, cùng đa tập xác suất có điều kiện nhưng gán lại theo thứ tự q_0, gán tráo cùng seed 42, và chuẩn hóa sau khi cộng qua từ. So với trung bình q_g, FP, P376, P376 hai bản. Chỉ tiêu chẩn đoán là phần mất 111 thuộc C chỉ có tên ở 32 từ photo. Dùng các quyết định của P376 gốc khi phân loại mọi thứ hạng mới. Báo cả phần mất khi y không nằm trong 32 từ của cả hai. Nếu không đồng thời giảm nhóm đích, cải thiện mAP cả hai split so với P376, vượt gán theo thứ tự gốc và cạnh tranh với hai bản, dừng. Không chọn điều kiện đối chứng làm ứng viên sau khi chấm.

[Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922) đối chiếu hình biến dạng khi sinh chuỗi, [MASED](https://arxiv.org/abs/2601.03500) nghiên cứu phá bố trí patch ở các tỉ lệ trong mô hình sinh, [Jigsaw](https://arxiv.org/abs/1603.09246) học từ sắp xếp mảnh. Ở đây thử nhận dạng có điều kiện theo từng tên photo trong một nhóm hữu hạn, dùng 2 trục thay đổi là hướng chi tiết và vị trí ô. Không nhận đối xứng, hoán vị hay công thức Bayes là mới. Điểm không đủ để kết luận novelty.

Chạy A100 qua training-free.ipynb. Giữ ảnh trùng, bootstrap ghép lớp 10.000 lượt seed 42, chấm KD-SBIR với mAP, P@K, trắng trong top 200 và hạng ảnh đúng đầu tiên. Thêm bớt, nhân bản, đảo gallery, thay sketch cùng lô và dựng từ pixel. Không mở TU-Berlin.
