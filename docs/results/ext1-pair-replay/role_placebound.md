# Độ nhạy lớn nhưng phần AP có thể cứu nhỏ

22/12/2026 · [Đăng ký](role_placebound-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bbound.py) · [Z](../../../experiments/ext1_pair_replay/role_nbound.py) · [Chương trình kiểm tra](../../../experiments/ext1_pair_replay/role_placebound_report.py) · [Bảng](role_placebound.txt).

Trên Ext‑1 phát triển, giữ toàn bộ gallery chuẩn. A là CLS nguyên bản, C dùng bản đồ chung và U chia đều như [phép đo chính](role_nativeplace.md). Chỉ thay phía sketch. Đối chiếu tổng theo từng lớp cho cả ba trạng thái với lần trước. Với mỗi truy vấn và từng trạng thái M thuộc C, U, đặt g(M)=AP(M)−AP(A). Trần mẫu cho bộ chọn là trung bình max(0, g(C), g(U)). Dùng nhãn sau chấm điểm. Báo điểm phần trăm @all với CI95 bootstrap 25 cụm lớp, 5.000 lần seed 42.

| Hệ | Chỉ chọn A,C | Chỉ chọn A,U | Chọn cả ba | Tỷ lệ có thể tăng |
|---|---:|---:|---:|---:|
| B1 | 0,689 | 0,914 | 1,274 [0,844, 1,780] | 44,78% |
| Z | 0,659 | 0,913 | 1,220 [0,806, 1,665] | 35,43% |

Nếu luôn dùng U, B1 mất 10,819 điểm ở nhóm bị hại và chỉ lấy lại 0,914 ở nhóm có lợi, tính trên toàn tập. Z lần lượt mất 10,829 và lấy lại 0,913. Chọn theo phần tăng nhỏ hơn giữa @all và @200 cho từng sketch có giá trị trung bình 0,923 và 0,925. Đây là tiêu chí đồng thời từng mẫu, không phải trần của min hai trung bình. Trần mẫu @all dưới 1,5 cho cả hai. Loại bộ chọn. Cận trên bootstrap còn vượt 1,5, không kết luận bất khả thi ở tập dữ liệu khác hay với cách đọc mới.

Phân tích phụ sau khi loại hướng này. Cho từng sketch, lấy mức cải thiện nhỏ hơn giữa hai hệ với cùng can thiệp, rồi lấy tốt nhất giữa A, C, U. Trên 14.178 sketch có nguồn lặp, trung bình đạt 0,523 so với 0,249 khi hoán vị trong cùng nguồn. Chênh lệch 0,274 [0,158, 0,410] cho thấy phần lỗi chung gắn với từng bản vẽ, nhưng độ lớn nhỏ. Giữ riêng hai từ điển, không sử dụng phép so này khi truy hồi.
