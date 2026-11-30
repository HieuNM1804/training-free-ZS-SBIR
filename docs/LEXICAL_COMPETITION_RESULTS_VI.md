# Mở rộng từ vựng: tử số và mẫu số phải thay đổi cùng nhau

Đây là chẩn đoán đại số, không phải method mới. Giữ nguyên CLIP, ảnh và các text bank đã kiểm chứng; tách thay đổi của tử số agreement và hai partition function khi bổ sung từ công khai. Tính riêng cho original/flip sketch rồi lấy trung bình. Toàn bộ chạy Kaggle offline, không gradient/training.

| Điều kiện | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| 601 từ gốc | 74,054 | 74,645 | 72,019 |
| Chỉ đổi mẫu số | 64,545 | 73,449 | 62,649 |
| Chỉ thêm tử số | 66,290 | 62,446 | 62,083 |
| Đổi cả hai: public union | 75,872 | 74,114 | 72,761 |

Mỗi benchmark dùng 768 query cũ và toàn gallery. Tương tác factorial theo query là +19,090/+12,864/+20,048 điểm: hai thay đổi riêng lẻ có tác động xấu nhưng bù nhau khi thực hiện đồng thời. Không thể quy thất bại của từ điển lớn đơn giản cho mẫu số softmax. Kết quả không xác định mọi nguyên nhân từ vựng và không chứng minh một cơ chế nhận dạng mới.

Nhánh chỉ thêm tử số không phải phân bố xác suất; hệ số lớn nhất ở photo Ext-2 đạt khoảng 92.209. Mọi giá trị hữu hạn, nhưng chính thang giá trị này có thể tác động thứ hạng. Không dùng nhánh này như thuật toán đề xuất hay tối ưu lại hệ số.

Endpoint gốc và public union khớp AP từng query với archive trước chính xác trong lượt chạy này; toàn bộ AP/precision được kiểm tra lại bằng công thức thứ hạng độc lập. Hash nguồn được kiểm tra. Không tiếp tục phát triển phép hiệu chỉnh similarity từ phép đo này.

[Protocol](LEXICAL_COMPETITION_PROTOCOL.md) · [Kiểm chứng](results/lexical-competition/remote-snapshot/verification.json). SHA-256 archive: `5debc236acd858cbf239eed7ec81dad0c6aa9e392a89dee11e8d19b7e167c2b4`.
