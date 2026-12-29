# P805–807 · Cụm mô tả nào giúp CLIP phân biệt lớp?

[Thiết kế](plan.md) · [Tất cả câu](bank.json) · [Dấu câu](punctuation.csv) · [Tám lớp](decomposition.csv) · [Phản ứng](response.csv) · [Mẫu mở rộng](expanded.csv) · [Ảnh hưởng chéo](spillover.csv)

Thăm dò có dùng nhãn chọn lớp và câu. Không tính vào mốc zero-shot. CLIP B/32 đóng băng, một RGB mỗi lần, sketch natural 49 patch, photo DD, dot giữa hai softmax β=90 trên riêng 601 tên Open Images. Giữ đủ 17.100 / 12.552 photo. Tách nguồn truy vấn khỏi P717. Tái sử dụng gallery và dữ liệu phát triển. Bootstrap cặp 10.000 lần theo nguồn cho AP lớp, theo lớp cho mAP, chưa hiệu chỉnh nhiều so sánh.

P805 dùng 40 sketch/lớp. Khi chỉ đổi sketch, chấm tốt hơn phẩy ở 7/8 lớp nhưng chỉ thắng câu mặc định ở 2/8. Khóa 5 thay đổi và giữ 3 tên. P806 chấm 1.558 / 1.283 sketch với nguồn khác, mAP đổi −0,062 / −0,067. P807 mở rộng đến mọi bản vẽ của cùng các nguồn P806 nên hai phép đo có phụ thuộc. Ext‑1 @all 8.581 sketch từ 75,020 thành 74,996, Ext‑2 @200 7.657 sketch từ 69,069 thành 69,244. Ext‑1 bốn lớp khảo sát tăng 0,866 nhưng 21 lớp khác giảm 0,210. Loại cách chọn câu riêng làm phương pháp chung.

Chỉ thay photo bằng `a photo of the harp. a triangular stringed instrument.` tăng AP cả 355/355 sketch, 81,602 lên 85,980, Δ +4,378 [4,170, 4,593]. Cụm chung cùng số token cho 83,781, dấu phẩy 84,791, mô tả dài P717 chỉ phía photo 80,468. Cả câu dài và câu thắng đều loại 49 windmill khỏi top 1 harp nhưng số photo harp đúng lần lượt 309 và 496 so với 398 gốc. Chỉ giảm nhầm lẫn chưa đủ. Riêng sketch dolphin tăng 1,732 [0,893, 2,678], skyscraper giảm 0,357 [−1,535, 0,870] dù cả hai tăng số lần top 1 đúng.

Chạy lại ngoại tuyến từ thư mục này với punctuation.py, report.py, report807.py và spillover.py cùng các npz đã lưu. Để tái lập trên GPU dùng cache P630/P717/P720, xem build.py, freeze.py, build807.py và transfer.py. Cột default trong contrast của expanded.csv chỉ câu đối chứng. Các cột sau default trong spillover.csv là chênh lệch.

## Phân nhóm theo top 1 của sketch

[Đóng góp vào mức tăng AP lớp](bytop.csv). Với dolphin, 183/373 sketch không đứng đầu đúng tên ở cả hai cách cho khoảng +1,28 trong tổng +1,73 điểm. Nhóm 48 sketch chuyển từ sai sang đúng góp +0,48. Phân nhóm sau đo chỉ mô tả chênh lệch, không quy nguyên nhân. Với harp, giữ sketch nguyên trạng, AP vẫn tăng ở cả 96 sketch không có harp đứng đầu. Chạy bytop.py để tái lập.
