# SpLiCE chuyển sang ZS-SBIR

Full unseen trên Kaggle hai T4, CLIP ViT-B/32 đóng băng và seed 42. Ext-1 có 14.179 query và 17.100 ảnh. Ext-2 có 12.694 query và 12.552 ảnh. Mọi cấu hình dùng evaluator KD-SBIR và sketch gốc cùng lật ngang.

| Cấu hình | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| semantic | 75.35 / 77.10 | 72.69 / 71.09 |
| centered_visual | 38.09 / 41.84 | 36.57 / 34.62 |
| reconstruction_0.1 | 69.35 / 75.06 | 68.14 / 66.06 |
| coefficients_0.1 | 66.09 / 71.84 | 65.26 / 62.75 |
| reconstruction_0.25 | 66.39 / 69.49 | 62.49 / 61.34 |
| coefficients_0.25 | 63.73 / 68.49 | 62.47 / 60.72 |
| paired-reconstruction_0.1 | 71.24 / 76.72 | 70.07 / 68.09 |
| paired-coefficients_0.1 | 66.49 / 73.22 | 66.57 / 63.25 |
| paired-reconstruction_0.25 | 67.60 / 70.66 | 64.68 / 63.47 |
| paired-coefficients_0.25 | 63.88 / 68.99 | 63.66 / 61.63 |
| fine-reconstruction_0.025 | 65.19 / 72.60 | 66.45 / 63.48 |
| fine-coefficients_0.025 | 51.10 / 57.68 | 51.59 / 47.83 |
| fine-reconstruction_0.05 | 67.85 / 74.82 | 68.41 / 65.59 |
| fine-coefficients_0.05 | 62.17 / 68.67 | 63.40 / 59.77 |
| fine-paired-reconstruction_0.025 | 68.59 / 76.67 | 71.31 / 68.03 |
| fine-paired-coefficients_0.025 | 55.67 / 67.05 | 61.31 / 55.46 |
| fine-paired-reconstruction_0.05 | 70.22 / 77.04 | 71.09 / 68.40 |
| fine-paired-coefficients_0.05 | 63.53 / 72.16 | 66.19 / 61.79 |
| semantic-reconstruction-semantic_reconstruction_0.025 | 72.37 / 73.45 | 66.58 / 65.88 |
| semantic-reconstruction-semantic_reconstruction_0.05 | 71.58 / 72.43 | 65.20 / 64.60 |
| semantic-reconstruction-semantic_reconstruction_0.1 | 70.57 / 71.35 | 63.73 / 63.19 |
| semantic-reconstruction-semantic_reconstruction_0.25 | 64.34 / 64.32 | 60.43 / 60.12 |

Dùng mã ADMM chính thức tại commit được lưu trong upstream.json. Đây là bản chuyển sang 601 danh từ Open Images đã duyệt, dùng gallery không nhãn để ước lượng mean ảnh. Tài nguyên này khác từ điển và tập dùng tính mean trong paper. Bản paired phân rã sketch bằng dictionary drawing rồi tái dựng qua dictionary photo. Hai mức phạt đầu là 0,1 và 0,25, sau đó bổ sung 0,025 và 0,05 trên unseen.

Trong các cấu hình tái dựng đã thử, mức 0,1 tốt nhất theo trung bình mAP cả hai split cho cả bản chung dictionary và bản paired. Bản chung đạt 69,35 / 68,14 mAP. Bản paired đạt 71,24 / 70,07. Semantic đạt 75,35 / 72,69. Tái dựng rồi đưa qua kênh Semantic cũng chưa vượt baseline. Kết quả âm giới hạn ở tài nguyên và các cấu hình đã thử.

Bộ giải batched được so với mã tác giả trên cùng 16 query. Chênh lệch, trace tối ưu và KKT nằm trong JSON. Chỉ các hệ số mỗi ảnh được suy ra. Trọng số CLIP và dictionary giữ cố định. Chưa chọn nhánh này làm contribution mới vì chưa đạt hiệu quả hoặc khác biệt phương pháp yêu cầu.

[Nguồn và giấy phép](upstream.json) · [Giao thức](protocol.md) · [Mã](run.py) · [Mã paired](paired.py) · [Toàn bộ số liệu](full-results.zip)

Lượt kiểm tra với toàn bộ 20.931 từ Open Images đã duyệt cũng hoàn tất trên full unseen. Giữ penalty 0,1 chọn từ lượt 601 từ. Bản chung dictionary đạt 65,90 / 73,01 ở Ext-1 và 64,36 / 62,31 ở Ext-2. Bản paired đạt 68,67 / 75,64 và 68,57 / 66,06. Các cặp số là mAP và precision theo đúng cutoff benchmark. Trong cấu hình này, mở rộng từ điển chưa khắc phục được khoảng cách với Semantic. Dictionary lớn cũng đổi mean và hình học giữa các atom, nên phép đo chưa phân lập tác động riêng của số từ.

Woodbury giải cùng hệ tuyến tính ADMM trong không gian 512 chiều. Điều kiện dừng đã được thay đổi và ghi trong protocol. Kiểm tra 32 ảnh với nghiệm tham chiếu 4.000 bước cho chênh objective tối đa 1,79e-7 và cosine tái dựng tối thiểu 0,99999964. Đây là kiểm tra trên mẫu nhỏ. KKT lớn nhất trên mười cache đầy đủ là 9,87e-5. Đối chiếu với mã tác giả trên bài toán 601 từ cho chênh hệ số tối đa 3,17e-5 và 7,39e-6. Những kiểm tra này xác nhận độ chính xác số ở mức đã đo, chưa chứng minh thứ hạng bất biến dưới mọi dung sai.

Đối chứng offset ở penalty 0,1 ước lượng độ lệch miền ảnh bằng chênh mean giữa dictionary drawing và photo. Nó giảm mAP paired từ 71,24 / 70,07 xuống 68,34 / 66,97. Bằng chứng này chưa hỗ trợ giả định mean shift của văn bản đại diện đúng cho mean shift giữa hai miền ảnh.

Các cấu hình vẫn là phép chuyển SpLiCE sang tài nguyên hiện tại. Chưa có method đạt mức tăng 4–5 điểm hoặc novelty cần cho contribution độc lập. TU chưa được chấm cho nhánh này vì các lựa chọn trên Sketchy đều còn thấp hơn baseline. [Từ điển đầy đủ](public-vocabulary-source.json) · [Kết quả Ext-1](full-vocab-sketchy_1.json) · [Kết quả Ext-2](full-vocab-sketchy_2.json) · [Trace bộ giải](full-vocab-solver-traces.json) · [Kiểm tra độ chính xác](precision-check.json)
