# Kiểm chứng sự tương ứng khi xoay ảnh

Toàn bộ unseen trên Kaggle với hai T4, CLIP ViT-B/32 đóng băng và seed 42. Ext-1 gồm 14.179 sketch và 17.100 ảnh. Ext-2 gồm 12.694 sketch và 12.552 ảnh.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75.35 / 77.10 | 72.69 / 71.09 |
| Cosine thị giác gốc | 30.29 / 41.63 | 36.34 / 33.84 |
| Tỷ số likelihood của phép ghép góc quay | 10.11 / 26.95 | 25.34 / 17.17 |
| Cùng phép tính sau tráo góc | 6.83 / 19.26 | 19.04 / 12.79 |
| Trung bình mọi cặp góc | 14.50 / 15.21 | 18.74 / 18.91 |
| Trung bình các góc cùng hướng | 15.98 / 17.83 | 20.72 / 20.44 |

Ảnh được đọc ở bốn góc quay 0, 90, 180 và 270 độ. Giả thuyết cần kiểm chứng là thứ tự phản ứng theo góc giữ được thông tin vật thể qua hai miền. Thuật toán so tổng likelihood của bốn phép ghép thuộc nhóm quay với tổng likelihood của 24 hoán vị. Thành phần theo từng hàng và cột được loại khỏi ma trận điểm trước phép so. Mỗi hoán vị sử dụng mỗi hàng và cột đúng một lần, nên bước trừ này chỉ đổi hằng số chung.

Trên các truy vấn Semantic chọn sai ảnh đứng đầu, phương pháp chọn đúng giữa ảnh đúng và sai mạnh nhất ở 51,62% / 49,00% truy vấn. Đối chứng tráo góc đạt 49,30% / 50,53%. Kết quả chưa xác nhận một lợi thế nhận dạng nhất quán qua hai split. Dừng phát triển nhánh.

Các phép kiểm tra quay lại chỉ số góc cho sai lệch dưới 0,00001. Khi sao chép cùng một view bốn lần, log likelihood ratio bằng 0. Hàm chấm thứ hạng dùng evaluator KD-SBIR, đối chiếu trực tiếp công thức AP đang cài trong kernel.

Chưa có bằng chứng cho methodological novelty đủ làm contribution của paper. Tính bất biến theo nhóm và dự đoán góc quay là các nguyên lý đã có prior art. Kết quả được giữ làm phép kiểm chứng giả thuyết.

[Mã trích đặc trưng](encode.py) · [Mã chấm điểm](score.py) · [Kết quả đầy đủ](full-results.zip)
