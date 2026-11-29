# Checkpoint nghiên cứu 30/11/2026

**Chưa đạt mục tiêu method mới và +4–5 mAP.** Không có cơ chế nào dưới đây được chọn làm contribution. Toàn bộ tính toán chạy trên Kaggle offline hai Tesla T4; local chỉ đọc/sửa code, truyền job và lưu artifact. Không push, deploy hoặc đổi checkpoint. Những con số này là pilot, không phải full unseen.

## Protocol và kết quả

Frozen OpenAI CLIP ViT-B/32, không gradient, seed 42, mỗi split lấy ngẫu nhiên 768 sketch, giữ toàn gallery 17.100/12.552 ảnh. Ext-1 dùng mAP@all/P@100; Ext-2 dùng mAP@200/P@200. Từng sketch độc lập. Baseline trung bình xác suất hai view, không trung bình embedding. Các hàng là chênh lệch điểm mAP so với 76,4591/71,6336 trên chính mẫu này.

| Cơ chế hoặc đối chứng | Ext-1 | Ext-2 | Kết luận |
|---|---:|---:|---|
| CLS → patch, giá trị ảnh trắng, block 8–11 | -0,80 | -1,28 | Loại |
| Trạng thái danh từ chung giữa prompt, từ block 0 | +0,31 | -0,28 | Không ổn định |
| Xóa MLP block 9 trên patch | -47,53 | -48,70 | Chẩn đoán tính cần thiết |
| Second-order lens, tổng block 8–10, query | -3,94 | -3,54 | Không đủ làm bộ đọc |
| Xóa 256 neuron thiên về miền | +0,32 | -0,24 | Không ổn định |
| SpLiCE-style reconstruction, lambda 0,05 | -3,59 | -2,77 | Loại bản thích nghi |
| Kiểm chứng CLS theo giả thuyết, trừ ảnh trắng | -2,86 | -3,84 | Loại |
| Độ phụ thuộc vào circuit khái niệm, query | -1,81 | -0,85 | Loại sau calibration |
| Khớp moment patch tại block 9 | -0,99 | +0,10 | Không ổn định |
| QuickGELU mở cổng sắc hơn tại block 9 | -0,16 | +0,06 | Không ổn định |
| Chuẩn hóa circuit theo can thiệp ngẫu nhiên, scale 1 | -13,72 | -13,57 | Loại |

Register audit không tìm thấy patch norm lớn nhất/trung vị >3 trên 512 sketch và 512 ảnh mỗi split qua 12 block. Đây chỉ là kiểm tra tiền đề của test-time registers. Hướng contour đã dừng theo yêu cầu, chỉ lưu đối chứng âm.

## Tín hiệu phản ứng can thiệp và giới hạn

Phản ứng với tám nhóm neuron bị vô hiệu hóa cho tín hiệu phân biệt cặp khó, nhưng retrieval độc lập vẫn kém semantic. Rerank top-200 bằng phản ứng thô tăng +0,486/+2,112; hơn rerank CLIP gốc +0,145/+0,398. Khoảng tin cậy bootstrap theo lớp của chênh lệch với CLIP gốc đều chứa 0. Bản centered tăng +0,52/+2,35, chỉ là đối chứng similarity, không phải contribution.

Oracle sắp hoàn hảo top-200 trên pilot Ext-1 chỉ tăng tối đa +1,123 mAP. Top-1000 có trần +6,857 nhưng các bộ đọc phản ứng hiện tại giảm điểm ở phạm vi đó. Đây là giới hạn theo mẫu và danh sách cố định, không phải bất khả thi cho mọi reranking.

## Artifact

Mã và kết quả nằm trong `research/mechanism_audit/<family>/`. Có AP/precision từng truy vấn, indices, seed, checksum và đối chứng. `dependencies.zip` lưu evaluator, native CLIP implementation, BPE và từ điển. Dependency archive SHA-256: `4127e740b477d7c9611185e383b0821cb7b5494183c710b74e886e2634f79a8c`.

Một lượt occupancy đầu dùng sai cosine và trung bình embedding đã bị loại; chỉ kết quả chạy lại đúng protocol được dùng. Không mở TU-Berlin trong checkpoint này. Hai split Sketchy đã dùng nhiều lần để khám phá nên cần báo cáo rõ rủi ro thích nghi vào benchmark.

## Quyết định nghiên cứu

Các phép can thiệp đã đo cho thấy một số circuit mang thông tin khái niệm, nhưng chưa cho thấy lợi ích đủ lớn so với Semantic Dot. Xóa hoặc làm suy yếu module không giải quyết được vấn đề. Fingerprint phản ứng can thiệp hiện chỉ có ích trong danh sách hẹp, có giới hạn oracle quá thấp trên Ext-1 và khoảng tin cậy theo lớp chưa xác nhận lợi ích so với rerank CLIP gốc. Các hướng này được giữ làm đối chứng âm; không tiếp tục dò layer, số neuron hoặc ghép thêm thành phần để nâng điểm.

GDA đã có trong lịch sử repo dưới nhánh gaussian-verification. TCA bản chính dùng bộ nhớ online; chưa tái lập vì không tương thích trực tiếp với xử lý sketch độc lập. Các số hiện tại chưa cho phép kết luận CLIP thiếu mọi thông tin cần thiết, hay không tồn tại method thỏa mục tiêu. Chỉ những cơ chế và cấu hình đã đo bị bác bỏ.

Đã kiểm tra 262 điều kiện có tensor AP từng truy vấn với bảng báo cáo và checksum trên Kaggle. Bản thân phép đối chiếu này kiểm chứng lưu trữ và số học của báo cáo, không chứng minh novelty, tính nhân quả hay khả năng tổng quát hóa.

Người dùng đã bác bỏ ngoại lệ OTI: nghiêm cấm gradient và training, kể cả pseudo-token đầu vào. [Đề xuất đã đóng](OTI_PILOT_SCOPE.md) chỉ giữ làm lịch sử, chưa được triển khai hay chạy. Không còn câu hỏi phê duyệt đang chờ. Prior art forward-only được phép triển khai và phải ghi novelty thấp, cần phát triển thêm.
