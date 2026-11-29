# Khôi phục circuit khái niệm: pilot không qua tiêu chí phát triển

Mục tiêu method độc lập và tăng 4–5 mAP chưa đạt. Cơ chế được chọn cho lượt này không qua tiêu chí đã ghi trước, nên dừng phát triển cấu hình này. Đây không phải bằng chứng rằng mọi circuit hoặc mọi activation patching đều thất bại.

## Kết quả và protocol

Kaggle offline hai Tesla T4, frozen OpenAI CLIP ViT-B/32, FP32 và tắt TF32. Mỗi split dùng 768 sketch seed 42, gallery đầy đủ 17.100/12.552 ảnh. Các query đã được dùng nhiều lần trong dự án, không phải holdout mới. Không gradient, training hoặc tối ưu pseudo-token. Nhãn chỉ được đọc khi tính metric.

| Phép đọc sketch | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Khôi phục circuit trên nền trắng | -3,592 | -0,954 |
| Khôi phục circuit trên nền xám | -3,214 | -1,599 |
| Loại cùng thông điệp khỏi sketch | -1,792 | -0,835 |
| Tráo circuit khái niệm trước khôi phục | -9,816 | -7,790 |
| Làm đều hoạt hóa theo vị trí patch | -3,829 | +0,322 |
| Native top-16 | -0,499 | -0,047 |
| Native FP32 đầy đủ | +0,005 | -0,013 |

Baseline cached Semantic Dot trên mẫu là 76,4591/71,6336. Tiêu chí sàng lọc là một cấu hình khôi phục tăng ít nhất 2 điểm trên cả hai split, vượt top-16 và phép loại thông điệp, đồng thời giữ chiều cải thiện khi đổi nền. Cả nền trắng và nền xám đều giảm điểm. Tráo circuit gây hại hơn cho thấy lựa chọn circuit mang một phần thông tin, nhưng chưa đủ tạo bộ đọc semantic tốt hơn.

## Kiểm chứng

Khôi phục ảnh trắng vào chính nền trắng có sai số 4,94e-8; nền xám 6,17e-8. Sai khác lớn nhất giữa chạy theo batch và từng ảnh trên mẫu kiểm tra là 1,043e-7. Chạy lại phần đuôi không can thiệp cho sai số embedding bằng 0. Các phép kiểm tra chỉ chứng minh hành vi trên mẫu đã đo, không bảo đảm tính nhân quả tổng quát.

Hash tham số trước/sau inference trùng nhau; mọi tham số được đóng băng và không có gradient. Đã đối chiếu 14 hàng AP/precision/delta với dữ liệu từng query và checksum tensor. Archive SHA-256: `5903cb8806315ecaa700794207b442aa52d031ffc0f8e10a88f0ca4f8613a945`.

## Giới hạn khoa học và quyết định

Trạng thái ảnh trắng/xám là mốc vận hành, không phải sự vắng mặt ngữ nghĩa đã được xác định nhân quả. Chuyển thông điệp có thể tạo trạng thái ngoài phân bố; circuit được chọn bằng xấp xỉ second-order và neuron có thể đa nghĩa. Pilot không phân biệt được hoàn toàn các nguyên nhân này. Nó đủ bác bỏ cấu hình retrieval đã thử, nhưng không đủ kết luận CLIP không còn thông tin hữu ích.

Không thêm fusion, không dò block hoặc số neuron để thay đổi tiêu chí sau kết quả. Không chấm TU-Berlin. Giữ cơ chế này trong danh sách failed cùng dữ liệu kiểm chứng; tiếp tục tìm gap khác. [Protocol](SUFFICIENCY_PROTOCOL.md) · [Verification](results/concept-sufficiency-restoration/remote-snapshot/verification.json) · [Source](../research/sufficiency/restoration.py).
