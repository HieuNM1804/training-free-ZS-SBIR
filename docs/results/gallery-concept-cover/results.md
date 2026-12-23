# Bộ khái niệm tự chọn từ gallery

Thử nghiệm dùng frozen OpenAI CLIP ViT-B/32, seed 42 và hai T4 trên Kaggle. Thuật toán greedy chọn tên công khai để tối đa tổng độ bao phủ của gallery. Các mức 32, 64 và 128 từ được so trên cả hai split Sketchy unseen. Chọn 64 từ theo trung bình mAP, khóa cấu hình rồi chấm đủ 30 lớp TU-Berlin. TU tự xây bộ từ từ gallery không nhãn của nó.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 |
|---|---:|---:|---:|
| Semantic 601 từ | 75,35 / 77,10 | 72,69 / 71,09 | 73,46 / 73,97 |
| Bao phủ 64 từ | 77,71 / 78,63 | 72,70 / 71,95 | 76,29 / 74,93 |
| Tần suất 64 từ | 76,54 / 77,75 | 72,76 / 71,98 | Chưa chấm |
| Từ phân biệt nhóm, 64 từ | 76,28 / 76,38 | 70,74 / 69,79 | Chưa chấm |

Mọi hàng Sketchy dùng đủ 14.179 / 12.694 sketch và 17.100 / 12.552 ảnh. TU dùng 2.130 sketch và 27.262 ảnh, đủ 30 lớp. Baseline và biến thể dùng cùng template, cùng phép lấy trung bình sketch gốc và lật ngang, cùng evaluator KD-SBIR.

Mức tăng mAP của bộ từ bao phủ là 2,36 / 0,01 / 2,82 điểm. Có 23/25, 12/21 và 26/30 lớp tăng điểm tương ứng. Bootstrap theo lớp chỉ mô tả độ biến thiên của kết quả đã chọn trên unseen. Nó chưa phải kiểm định xác nhận độc lập. [Chẩn đoán theo lớp](class-transfer-audit.json)

Giữ nguyên tập 64 từ, ablation tách việc bỏ các tọa độ ngoài tập từ và chuẩn hóa lại xác suất trên tập từ đó.

| Cách dùng 64 từ | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 |
|---|---:|---:|---:|
| Chỉ giữ tọa độ được chọn | 75,40 / 78,62 | 73,81 / 72,33 | 73,56 / 75,40 |
| Chuẩn hóa lại gallery | 77,74 / 78,63 | 72,76 / 72,01 | 76,37 / 75,09 |
| Chuẩn hóa lại query | 75,31 / 78,58 | 73,77 / 72,27 | 73,41 / 75,34 |
| Chuẩn hóa lại cả hai | 77,71 / 78,63 | 72,70 / 71,95 | 76,29 / 74,93 |

Phần tăng ở Ext-1 và TU chủ yếu xuất hiện khi chuẩn hóa lại gallery. Trên Ext-2, giữ nguyên xác suất sau khi bỏ tọa độ ngoài tập từ tốt hơn chuẩn hóa lại. Vì query còn có hai view được lấy trung bình, chuẩn hóa lại từng view có thể làm thay đổi hướng của vector tổng hợp. Nếu chỉ chia một vector query cuối cho một hằng số dương, thứ hạng dot product không đổi. Các ablation TU này là chẩn đoán sau khi chấm cấu hình khóa, chưa được dùng để chọn một cấu hình TU mới. [Mã ablation](ablation.py) · [Ext-1](ablation-sketchy_1.json) · [Ext-2](ablation-sketchy_2.json) · [TU](ablation-tuberlin.json)

Với query cố định và tập từ S, đặt m(g) là tổng xác suất gán cho S của photo g trong phân bố 601 từ. Chuẩn hóa photo trên S tạo điểm bằng điểm dot product chỉ giữ tọa độ S chia cho m(g). Đây là đẳng thức đại số. Phép đo với 256 query và toàn gallery của mỗi split cho sai lệch tối đa dưới 2 × 10⁻¹⁵ ở FP64. Kiểm tra này xác nhận cơ chế chuẩn hóa cụ thể, còn bảng ablation xác định ảnh hưởng của nó đến mAP. Do yêu cầu nghiên cứu loại các phương pháp chỉ hiệu chỉnh similarity, mức tăng hiện tại chưa đủ cơ sở để chọn nhánh này làm contribution chính. [Kiểm chứng đẳng thức](conditioning-identity.json)

Đối chứng phân biệt nhóm xây 128 nhóm ảnh không nhãn, rồi chọn từ để bao phủ độ chênh lệch logits giữa các cặp nhóm. Cả ba mức 32, 64 và 128 từ đều giảm mAP Ext-2 so với Semantic. Đối chứng này chạy sau khi cấu hình bao phủ đã được khóa và chấm TU.

Kết quả xác nhận chọn tập từ có ích ở Ext-1 và TU theo giao thức đang dùng, nhưng chưa đạt tăng 4–5 điểm trên các benchmark. Facility location là thuật toán đã có. Phép chuyển sang từ điển truy hồi hiện tại chưa đủ methodological novelty để thành contribution riêng. Chưa chọn nhánh này làm method chính. [Nguồn nguyên lý, ICML 2015](https://proceedings.mlr.press/v37/wei15.html)

Một chẩn đoán sau đó chấm cùng thứ hạng bằng cả hai cutoff của KD-SBIR. Mọi hàng đều dùng đủ unseen. Các cột bổ sung phục vụ phân tích cơ chế, còn định nghĩa benchmark chính vẫn như bảng đầu.

| Điều kiện | Ext-1 mAP@all | Ext-1 mAP@200 | Ext-2 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|---:|---:|
| Semantic | 75,35 | 78,25 | 70,40 | 72,69 |
| Chỉ giữ 64 tọa độ | 75,40 | 79,52 | 71,28 | 73,81 |
| Chuẩn hóa lại gallery | 77,74 | 79,30 | 72,46 | 72,76 |
| Chuẩn hóa lại cả hai | 77,71 | 79,32 | 72,40 | 72,70 |

Điểm này sửa cách diễn giải ban đầu về khác biệt giữa các split. Với cùng mAP toàn gallery, cấu hình khóa tăng 2,36 điểm ở Ext-1 và 2,00 điểm ở Ext-2. Với mAP@200, mức tăng tương ứng là 1,07 và 0,01. Do đó, mức tăng thấp của benchmark Ext-2 chưa đủ để kết luận phương pháp chỉ hoạt động trên dữ liệu Ext-1. Cutoff đóng vai trò quan trọng. Các phép đo hiện tại chưa phân lập toàn bộ tác động của dữ liệu và cutoff, cũng chưa chứng minh một cơ chế xuyên miền mới. [Mã chẩn đoán](cutoff.py) · [Ext-1](cutoff-sketchy_1.json) · [Ext-2](cutoff-sketchy_2.json)

[Giao thức](protocol.md) · [Khóa TU](tu-lock.json) · [Kết quả đầy đủ](full-results.zip) · [Mã](run.py) · [Đối chứng phân biệt nhóm](contrast.py) · [TU](tu.py)
