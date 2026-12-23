# Nghịch đảo kênh gọi tên từ gallery

Full unseen với CLIP ViT-B/32 đóng băng, seed 42, hai T4. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| semantic | 75.35 / 77.10 | 72.69 / 71.09 |
| agreement | 80.60 / 80.12 | 75.58 / 73.27 |
| photo_1 | 74.04 / 73.15 | 64.59 / 62.96 |
| photo_128 | 61.19 / 69.46 | 60.47 / 56.46 |
| drawing_128 | 61.43 / 69.12 | 60.42 / 55.89 |
| joint_1 | 74.79 / 74.04 | 64.80 / 62.59 |
| joint_128 | 61.30 / 68.97 | 59.13 / 54.87 |

agreement dùng đúng 128 nhóm ảnh và posterior ứng viên của đối chứng đã có. photo_1 và photo_128 dùng 1 và 128 cập nhật EM của phân bố chủ thể, với kênh giữ cố định. drawing và joint đổi kênh quan sát bằng hai template đã khóa. Các bước EM giảm cross-entropy nhưng retrieval giảm trên cả hai split.

Chẩn đoán trên photo chưa tham gia ước lượng kênh cho thấy phép nghịch đảo tăng accuracy của chủ thể. Trên sketch, accuracy giảm. Nhãn chỉ dùng để đọc thành phần lớp của các nhóm sau khi kênh được tính. Những accuracy này là chẩn đoán hồi cứu. Chúng không thay thế mAP.

Xóa ngẫu nhiên patch photo, giữ 12, 25 hoặc 37 trong 49 patch, rồi đọc CLIP ba lần giúp kiểm tra mô hình thiếu thông tin. RNG lấy từ seed 42 và đường dẫn ảnh để độc lập với batch và worker. Đối chứng nhiệt độ khớp entropy trung bình của từng mức xóa. Kênh xóa patch chưa vượt khớp trực tiếp trên sketch. Mức giữ 12 patch còn thấp hơn đối chứng nhiệt độ ở cả hai split.

Kết quả bác bỏ việc coi phân bố từ của sketch là hỗn hợp của các kênh photo trung bình theo công thức đã thử. Việc làm photo thiếu patch ngẫu nhiên chưa khắc phục được khác biệt này. Nhánh hiện tại dừng ở chẩn đoán, chưa tạo contribution mới. TU chưa được chấm cho nhánh vì các điều kiện trên Sketchy đã thấp hơn đối chứng.

[Giao thức và prior art](protocol.md) · [Mã chạy](run.py) · [Chẩn đoán miền](audit.py) · [Xóa patch](erasure_encode.py) · [Đối chứng entropy](erasure_audit.py) · [Kết quả đầy đủ](full-results.zip)
