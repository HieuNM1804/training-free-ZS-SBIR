# Tăng số ô nhìn thấy nét làm giảm điểm khi các cửa sổ chồng lấn

[Giao thức 88d98822](INK_COVERAGE_PROTOCOL.md) · [Mã 6893fb1a](patchstudy/ink_coverage.py) · [Ext-1](patchstudy/ink_coverage_1.json) · [Ext-2](patchstudy/ink_coverage_2.json)

**Loại cách đổi bước lấy patch này.** Cùng một sketch và 49 mã vị trí gốc, tăng số ô nhìn thấy nét từ 16,61 lên 35,88 và từ 16,31 lên 36,32 làm mAP giảm 17,69 [11,95, 23,95] và 19,27 [13,43, 25,84] điểm. Ngay cả khi loại các tọa độ bị lặp chính xác, số ô còn 35,78 và 36,23. Hai cửa sổ khác tọa độ vẫn có thể cùng chứa một đoạn nét.

| Cách lấy mẫu | Ext-1 mAP@all | P@100 | Trắng (%) | Hạng đầu | Ext-2 mAP@200 | P@200 | Trắng (%) | Hạng đầu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P376 | 76,44 | 82,22 | 7,03 | 74,09 | 75,32 | 73,29 | 5,29 | 38,08 |
| Căn giữa | 76,34 | 81,98 | 7,46 | 77,39 | 74,49 | 72,64 | 5,48 | 39,68 |
| Phóng to liền mạch | 74,90 | 80,45 | 7,24 | 74,54 | 73,60 | 71,62 | 6,15 | 43,81 |
| Đổi bước lấy patch | 58,76 | 63,35 | 14,26 | 141,75 | 56,05 | 53,69 | 12,06 | 96,48 |

Trắng là tỷ lệ sketch không có kết quả đúng trong top 200. Hạng đầu lấy trung bình trên tất cả các truy vấn, tính từ 1. Khoảng 95% từ bootstrap ghép theo lớp 10.000 lần, seed 42.

## Nhóm định trước có cạnh dài tối đa 160 pixel

| Split | Số sketch | Số ô trước → sau | mAP gốc | Phóng to | Đổi bước | Chênh đổi bước với gốc, CI 95% |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | 8.008 | 13,03 → 40,79 | 74,26 | 72,44 | 45,61 | −28,65 [−36,45, −20,94] |
| Ext-2 | 7.512 | 12,83 → 41,01 | 72,21 | 70,79 | 42,70 | −29,51 [−37,67, −21,47] |

Với ảnh lớn hơn 160, mức giảm khi đổi bước là 3,47 / 4,43. Ở toàn tập, phóng to chênh −1,54 [−3,55, +0,49] / −1,72 [−3,20, −0,32] so với gốc. Dữ liệu bác bỏ dự đoán về lợi thế ở nhóm nhỏ. Không thể quy hoàn toàn thiệt hại cho số lượng ô vì chồng lấn cũng phá tính liên tục của nét qua biên. [Quan sát P431](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P431/README.md) so sánh các bản vẽ khác nhau, có thể khác về chi tiết thực.

Chạy training-free.ipynb trên A100 với 10 worker, dùng các đầu vào của [phân tích lỗi](DIRECT_GAP_RESULTS.md). Ảnh rỗng bằng 0 trên cả hai tập. Thứ tự counts trong JSON là cạnh dài đã chặn dưới, số ô gốc, căn giữa, zoom, đổi bước, số ô đổi bước khác tọa độ và tỷ lệ rỗng. Tái tạo Q và thử một sketch riêng lẻ cho sai số dưới 2e−6. Ở mức embedding, chấm một cặp riêng, đảo, thêm và lặp ảnh hoặc truy vấn cho sai lệch tuyệt đối dưới 2e−15. Photo trong đối chứng này dùng cache B cố định. Chưa kiểm tra dựng lại chỉ mục từ RGB cho ứng viên này.
