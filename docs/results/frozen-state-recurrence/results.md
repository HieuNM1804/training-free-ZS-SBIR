# Đọc lặp trạng thái cuối của CLIP

Toàn bộ unseen của hai split Sketchy trên Kaggle hai T4, seed 42. Mỗi ảnh giữ cố định patch và dùng lại block cuối đã đóng băng để cập nhật CLS.

| Số lượt đọc | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| 1 | 74.59 / 76.09 | 71.58 / 70.09 |
| 2 | 74.20 / 75.98 | 71.01 / 69.58 |
| 4 | 74.41 / 76.17 | 71.15 / 69.75 |
| 8 | 74.44 / 76.18 | 71.17 / 69.76 |

Sau 8 lượt, tỷ lệ sketch có thay đổi tương đối CLS dưới 1% là 75,48% ở Ext-1 và 81,31% ở Ext-2. Với photo, tỷ lệ tương ứng là 65,64% và 69,06%. Đây là dấu hiệu ổn định hữu hạn, chưa chứng minh hội tụ toán học.

Lặp block làm mAP giảm ở cả hai split so với một lượt đọc. Dừng phát triển biến thể hiện tại. Tất cả biến thể dùng nguyên hướng ảnh. Semantic đang dùng thêm sketch lật ngang và đạt 75,35 / 77,10 ở Ext-1 cùng 72,69 / 71,09 ở Ext-2.

Deep Equilibrium Models cung cấp nguyên lý xem suy luận dưới dạng điểm cố định. Paper đó huấn luyện mô hình implicit. Nó không chứng minh rằng block CLIP đã huấn luyện một chiều sẽ tạo điểm cố định phù hợp cho retrieval khi tái sử dụng. Kết quả pilot ở đây chưa hỗ trợ nhận định đó. [NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

[Mã](pilot.py) · [Giao thức](protocol.md) · [Kết quả đầy đủ](full-results.zip)
