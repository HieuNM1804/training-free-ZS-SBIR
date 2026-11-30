# Trạng thái nghiên cứu ngày 30/11/2026

**Chưa phát triển được method mới đạt yêu cầu contribution độc lập và tăng 4–5 điểm mAP.** Không chọn một đối chứng yếu làm method chính. Goal chưa hoàn thành.

Florence trước đó được dùng để thử chuyển sketch thành ngôn ngữ bằng một mô hình sinh đóng băng. Đó là đối chứng đổi nguồn semantic, không phải can thiệp vào CLIP; hướng này đã dừng sau phản hồi của người dùng. Những thử nghiệm mới trong báo cáo này chỉ dùng CLIP B/32 đóng băng và dữ liệu/WordNet đã có ở Kaggle. Không gradient, training hay inference local; không push/publish.

## Kết quả retrieval mới

| Phép thử | Quy mô | Kết luận |
|---|---|---|
| [Centroid từ tên/định nghĩa WordNet](LEXICAL_CENTROID_RESULTS.md) | 256 query mỗi split, full gallery | Biến thể tốt nhất vẫn thấp hơn baseline khoảng 11,7–15,9 mAP. Không phải tái lập đầy đủ CaSED. |
| [Suy luận chung một khái niệm](SHARED_CONCEPT_RESULTS.md) | 768 query mỗi split, full gallery | Lợi ích riêng của coupling: 0/0/+0,000499 mAP. Bayes factor quy về tích vô hướng posterior. |
| [Phân phối categorical tích phân](CATEGORICAL_CONCEPT_RESULTS.md) | 768 query mỗi split, full gallery | Joint so với independent: -0,957/-0,005/+0,059 mAP. Không có lợi ích liên miền có ý nghĩa. |
| [Can thiệp positional embedding](POSITIONAL_PRIOR_RESULTS.md) | 256 query mỗi split, full gallery | Giảm khoảng 49–60 mAP; native forward và parameter hash đã được kiểm tra. |

Các kết quả oracle sau chỉ là chẩn đoán, không phải mAP: [giới hạn ghép một–một](MATCHING_CAPACITY_RESULTS.md), [hình học quan hệ](RELATIONAL_GEOMETRY_RESULTS.md), [phân bố từ theo lớp](CATEGORICAL_EMISSION_AUDIT.md), [factorial prompt](PROMPT_EMISSION_RESULTS.md), [shared support](SHARED_SUPPORT_RESULTS.md), [mô hình phân cấp](HIERARCHICAL_EMISSION_RESULTS.md).

## Bằng chứng và giới hạn

Sketch và photo cùng lớp vẫn có phân bố từ khác nhau sau khi cân bằng cỡ mẫu và dùng cùng prompt bank. Tuy nhiên, khác phân bố không đồng nghĩa không thể ghép đúng lớp: mô hình common-frequency vẫn xếp các lớp đúng tốt hơn nhiều biến thể linh hoạt hơn. Vì thế không thể dùng sự khác biệt phân bố làm bằng chứng đủ cho một thuật toán mới.

Các mô hình coupling đã thử giữ được lợi ích từ gộp nhóm, nhưng chưa tạo lợi ích riêng từ thông tin cross-domain. Can thiệp sâu vào mạng cũng không tự tạo novelty. Những kết quả này loại các cấu hình cụ thể, không chứng minh training-free ZS-SBIR là bất khả thi.

Khảo sát bổ sung bao gồm CaSED, BHC/HDP và thống kê overlap; các phương pháp CLIP như Frolic, CDPS, TCLIP, MovMF-CLIP, LiRA-CLIP, COLA và ViTPrompt. Các trường hợp cần nhãn, EM/fit, gradient hoặc backbone khác được phân biệt rõ; không tuyên bố đã tái lập khi chỉ đọc paper. Xem [checkpoint prior art](CLIP_RESEARCH_CHECKPOINT_1430_VI.md) và [giới hạn áp dụng](ADDITIONAL_PRIOR_ART_BOUNDARIES.md).

Full-run independent-cut trước đây đạt khoảng 80,784/78,748/77,305 so với baseline 75,342/72,687/73,459 trên Ext1/Ext2/TU. Kết quả đó có novelty thấp và chưa đạt mục tiêu TU khoảng 80; các pilot mới không thay thế nó bằng một contribution hợp lệ. Không có claim rằng paper đã sẵn sàng.

Mã, nguồn kiểm chứng, AP từng query và archive hash được liên kết trong từng báo cáo. Các feature lớn được giữ trên Kaggle. Các nhánh được commit local riêng để có thể kiểm tra lại. Cần một giả thuyết mới có bằng chứng phân biệt với pooling, đổi similarity và mô hình xác suất đã thử; hiện chưa có candidate đủ cơ sở để lựa chọn.
