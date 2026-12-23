# Giải mã khi một phần attention head bị nhiễu

Pilot dùng toàn bộ unseen của hai split Sketchy với CLIP ViT-B/32 đóng băng, seed 42 và hai T4. Các head đã có trong CLIP cung cấp phân bố trên 601 danh từ. Với mỗi chủ thể trong gallery, một head có thể đưa ra quan sát phụ thuộc chủ thể hoặc quan sát nhiễu từ phân bố biên. Tỷ lệ head đáng tin cậy dùng prior đều trên đoạn 0 đến 1.

Mô hình lấy tổng xác suất qua mọi tập head đáng tin cậy và tích phân tỷ lệ đó. Với H head, hệ số của một tập có k phần tử bằng 1 chia cho tích của H+1 và tổ hợp H chọn k. Quy hoạch động trong miền log tính tổng này chính xác. Khi mọi likelihood ratio bằng 1, log evidence bằng 0 trong sai số dưới 1e-10.

| Accuracy giải mã chủ thể trên sketch (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| Đầu ra tổng hợp, cùng ảnh gốc | 78,56 | 73,50 |
| Tích likelihood của 12 head | 68,82 | 62,79 |
| Tích phân các tập head có thể bị nhiễu | 70,44 | 64,02 |
| Tích phân với kênh ý nghĩa chung của đầu ra tổng hợp | 70,25 | 64,39 |

Các tỷ lệ này là chẩn đoán hồi cứu. Kênh được xây từ gallery không nhãn, sau đó dùng nhãn để chấm thành phần lớp của các nhóm. Chúng không phải mAP. Các head chỉ dùng ảnh gốc, nên hàng đối chứng cùng ảnh gốc là so sánh trực tiếp.

Lượt truy hồi đầy đủ dùng 14.179 sketch và 17.100 ảnh ở Ext-1, cùng 12.694 sketch và 12.552 ảnh ở Ext-2. Các hàng dùng chung posterior gallery và evaluator KD-SBIR.

| Truy hồi | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75,35 / 77,10 | 72,69 / 71,09 |
| Đối chứng 128 nhóm ảnh | 80,60 / 80,12 | 75,58 / 73,27 |
| Tích likelihood nhiều head | 64,71 / 67,32 | 62,28 / 59,78 |
| Tích phân head nhiễu | 67,14 / 68,65 | 63,20 / 60,87 |
| Tích phân với kênh ý nghĩa chung | 68,41 / 68,43 | 61,87 / 60,49 |

Các biến thể nhiều head chỉ đọc sketch gốc. Semantic và đối chứng 128 nhóm dùng thêm sketch lật ngang. Đối chứng accuracy cùng ảnh gốc ở bảng trên đã tách ảnh hưởng của khác biệt này. Kết quả truy hồi vẫn chưa đạt mục tiêu. Các score tensor chỉ dùng nhãn tại bước chấm thứ hạng. [Mã retrieval](rank.py) · [Ext-1](retrieval-sketchy_1.json) · [Ext-2](retrieval-sketchy_2.json)

Tích phân cải thiện nhẹ so với tích likelihood, nhưng vẫn thấp hơn đầu ra tổng hợp trên cả hai split. Với photo giữ lại, mô hình đạt 96,08 / 94,69, tương đương tích likelihood 96,18 / 94,71. Kết quả chưa khắc phục được lỗi chuyển từ photo sang sketch. Đổi sang kênh ý nghĩa chung cũng chưa cải thiện đủ.

Mô hình inlier và outlier có prior art lâu đời trong ước lượng hình học, điển hình MLESAC. Phân rã head của CLIP cũng có prior art. Tích phân chính xác ở đây không đủ để tuyên bố một contribution mới. Pilot hiện tại dừng ở mức kiểm chứng cơ chế vì hiệu quả còn dưới đối chứng. [MLESAC](https://doi.org/10.1006/cviu.1999.0832) · [Phân rã CLIP, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/5085a2b8c298edeadc46b9ffe6df5f64-Paper-Conference.pdf)

[Mã pilot](pilot.py) · [Đối chứng kênh chung](common_channel.py) · [Kết quả và log](full-results.zip)
