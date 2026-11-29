# Audit theo tầng: chưa có readout vượt semantic

Đây là diagnostic có nhãn ở evaluator, **không phải mAP hoặc method mới**. Mỗi split lấy 768 sketch và 2.048 ảnh, original view, seed 42. Mỗi anchor có 32 cặp positive/negative; negative được chọn qua category khác. Mọi tầng dùng cùng cặp, không có probe, training hoặc gradient.

| Hướng và readout | Ext-1 class-macro win (%) | Ext-2 class-macro win (%) |
|---|---:|---:|
| Sketch→photo, native visual | 79,1475 | 77,2221 |
| Sketch→photo, CLS block cuối | 84,9703 | 82,8686 |
| Sketch→photo, semantic | 95,0990 | 94,8113 |
| Photo→sketch, native visual | 92,0505 | 90,0957 |
| Photo→sketch, CLS block cuối | 92,3441 | 90,5312 |
| Photo→sketch, semantic | 95,5233 | 95,4779 |
| Sketch→sketch, semantic | 95,1083 | 94,2271 |
| Photo→photo, semantic | 98,3294 | 98,3281 |

Semantic vượt cả 24 readout CLS/patch-mean ở 12 block và native embedding trên bốn hướng ở cả hai split. CLS block cuối tốt hơn visual đã chiếu trong phép đo này, nhưng chưa vượt semantic. Không có cơ sở chọn một tầng trung gian hoặc fusion từ bảng này để tuyên bố giải được cross-domain gap. Khác biệt hai chiều phụ thuộc quần thể anchor/candidate và cách lấy mẫu, không chứng minh cosine mất tính đối xứng.

## Các cặp semantic xếp sai

Ở hướng sketch→photo, semantic sai 1.089/24.576 cặp Ext-1 và 1.331/24.576 cặp Ext-2. Native visual sửa được 549/694 cặp này, nhưng làm sai thêm 4.522/4.981 cặp semantic đúng. CLS block cuối sửa 558/621 cặp và làm sai thêm 3.045/3.586 cặp.

Oracle cho phép biết nhãn rồi chọn tùy readout sửa được 1.046/1.249 lỗi. Đây không phải thuật toán và không chứng minh một cơ chế chọn khả thi; union của nhiều quyết định yếu cũng có thể rất cao. Không chuyển số cặp oracle thành dự đoán tăng mAP. Follow-up này tính ties là incorrect, khác quy ước nửa điểm cho ties của bảng audit gốc.

Đối chứng bổ sung xác nhận vấn đề này. Giữ nguyên toàn bộ quan hệ đồng thuận/bất đồng giữa 25 readout trên mỗi cặp, nhưng đảo chung dấu các margin bằng một đồng xu công bằng. Với cặp có cả readout đúng và sai, oracle vẫn luôn tìm được một readout đúng; với cặp hoàn toàn đồng thuận, xác suất là 1/2. Kỳ vọng null tính chính xác bằng số cặp mixed cộng một nửa số cặp đồng thuận, không cần mô phỏng hoặc gradient. Đây là phép kiểm tra multiplicity, không phải giả thuyết rằng random-sign là một mô hình retrieval thực tế.

| Hướng | Oracle quan sát Ext-1 / Ext-2 | Kỳ vọng null Ext-1 / Ext-2 |
|---|---:|---:|
| Sketch→photo, phần lỗi semantic được sửa (%) | 96,0514 / 93,8392 | 96,8320 / 94,5530 |
| Photo→sketch, phần lỗi semantic được sửa (%) | 98,0103 / 97,9945 | 98,5763 / 98,5131 |

Không có cặp tie trong bốn tập lỗi này. Oracle quan sát không vượt kỳ vọng null, nên trần oracle cao không cung cấp bằng chứng tích cực về khả năng chọn tầng để sửa lỗi. Không suy ra mọi readout thiếu thông tin: kết luận chỉ giới hạn ở giá trị của thống kê oracle này. Nguồn và phép đếm được lưu trong `oracle_null.py` và hai report `*-oracle-null.json`.

## Kiểm chứng và giới hạn

Hai T4 Kaggle offline, FP32/TF32 off, eval/inference_mode, requires_grad false. Hash parameters trước/sau không đổi. Labels chỉ tạo cặp đánh giá; forward không nhận labels. Positive/negative labels và self-exclusion được kiểm tra trên toàn bộ cặp.

Independent FP64 replay dùng hai dot products riêng, kiểm tra 32 anchor đầu mỗi hướng cho cả 26 representation. Đây là kiểm chứng subset, không full replay. Nguồn và evidence hashes lưu cùng report; features, pair indices và per-anchor outcomes lớn giữ tại Kaggle `/kaggle/working/clip-rank/layer-domain-separability-audit/`.

[Reports và verification](results/layer-separability/verification.json). Archive source/report/log SHA-256 `6282c3f0303911b290fb7167d62da4a6b9b7b5cf1ce77cf50464b35ff55b07eb`. Các phép so sánh này mang tính mô tả, không có causal intervention và không chứng minh toàn mạng thiếu thông tin. Mục tiêu method mới +4–5 mAP vẫn chưa đạt.

Archive bổ sung chứa đối chứng oracle-null có SHA-256 `f106d11b80acfa285c72db4a21503a60b1157c3699394bfbfeb087aae0a6943e`.
