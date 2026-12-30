# P1053 · Phần mAP còn mất tập trung ở đâu?

Đọc lại AP của P1052 và Z gốc trong P865, dùng hạng tên sketch P1028 để chia **cùng một tập truy vấn** sau khi chấm. Tên không ánh xạ có hạng 0, vẫn tính trong tổng. Hạng của P1028 được đo trên N49. Không dùng tên hoặc hạng để suy luận. Hai tập đã dùng phát triển.

| Chỉ số | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| Tỷ lệ sketch có tên ở hạng 33 trở đi | 27,41% | 35,06% |
| Phần mất của Z đến từ nhóm này | 70,36% | 73,06% |
| Phần mất của P376 đến từ nhóm này | 71,25% | 75,11% |
| AP trung bình Z trong nhóm | 36,09 | 44,34 |
| AP trung bình Z ở hạng 2–32 | 87,65 | 92,63 |
| Lớp có AP nhóm sau 32 thấp hơn nhóm 2–32, trên tổng lớp có cả hai nhóm | 23/23 | 18/18 |

Phần mất của nhóm G bằng tổng (100 − AP) trên G chia tổng (100 − AP) toàn tập, AP theo thang 100. Khoảng tin cậy trong [bảng](loss.csv) dùng bootstrap lớp 10.000 lượt, seed 42. Nếu giữ nguyên các truy vấn còn lại, Z cần tăng 17,87 / 19,15 AP ở nhóm này để đạt 80. Phân nhóm có thể phản ánh độ khó của sketch. Chưa chứng minh đẩy tên lên cao sẽ cải thiện AP.

## Hướng kiểm tra tiếp theo, chưa chấm

Kiểm tra xem hai ảnh cùng kích hoạt các từ giống nhau có khác nhau về vị trí tương đối của các vùng hỗ trợ từng từ hay không. So với đối chứng tráo liên kết giữa từ và bản đồ vùng trong cùng ảnh, giữ nguyên xác suất từ toàn ảnh. Tách ảnh hưởng của tư thế và độ phổ biến của từ. Nếu hiệu ứng không bền ở cả hai tập, loại giả thuyết.

Dùng Z gốc 75,10 / 73,29 cố định, so thêm với P376 76,44 / 75,32. Đề xuất giữ phương pháp độc lập khi tăng ít nhất 4 điểm trên từng tập so với Z, CI 95% ghép lớp có cận dưới dương. Đích cuối ít nhất 80 trên cả hai. Không dùng biến thể tăng 1–2 điểm làm nền cho lượt tiếp theo.

Chạy `python -B audit.py` tại thư mục này. [Checksum đầu vào](inputs.json).
