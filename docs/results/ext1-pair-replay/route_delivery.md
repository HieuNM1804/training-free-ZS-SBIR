# Khi phiếu của patch gợi ý tên thứ hai, đầu ra cuối nghe theo bao nhiêu lần?

18/12/2026 · research/ordered-spatial-projection trên e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](route_delivery-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_delivery.py) · [Dữ liệu](route_delivery.npz) · [CPU](../../../experiments/ext1_pair_replay/route_delivery_report.py) · [Số liệu](route_delivery.txt)

Dùng chính hai tên a, b có tọa độ z lớn nhất từng ảnh gốc, theo thứ tự. F là phiếu của thông điệp patch với truy vấn cố định trên 49 ô, FF là thay trực tiếp phân bố đó vào block cuối giữ khối lượng tự đọc gốc và các đường còn lại của CLS. P là [phép chiếu thứ tự](ordered_spatial.md) đã loại. [Dấu Y](route_reversal.md) âm khi b được ảnh của lớp tương ứng ở miền kia ủng hộ hơn sau khi trừ lớp khác. Chỉ dùng Y sau chấm.

| Miền có F ưu tiên b | Cách thay | Thu hẹp biên a,b | b vượt a, CI95 | b lên hạng nhất |
|---|---|---:|---:|---:|
| Sketch, 3.982 ảnh |P|52,41%|9,42% [7,52, 11,61]|8,79%|
| Sketch, 3.982 ảnh |FF|54,19%|28,30% [23,58, 33,61]|22,65%|
| Photo, 4.198 ảnh |P|56,69%|13,55% [11,76, 15,43]|12,36%|
| Photo, 4.198 ảnh |FF|58,84%|28,35% [24,78, 31,88]|23,56%|

Trên 375 sketch P thực sự làm b vượt a, 232 có Y âm. Nếu chỉ sửa sketch và giữ tất cả photo như cũ, 232 truy vấn đó tăng trung bình 0,805 [0,397, 1,215] điểm AP. 143 truy vấn còn lại giảm 1,402 [0,453, 2,375] điểm. Quy về toàn tập, hai nhóm đóng góp lần lượt +0,013 và −0,014 mAP. Nếu thay cả hai miền thì hai đóng góp là +0,017 và −0,012. Khi thay trực tiếp FF ở cả hai miền, 704 truy vấn đồng thời đảo và có Y âm tăng 2,952 [1,477, 4,381] điểm AP trong nhóm, quy toàn tập chỉ còn +0,147 [0,069, 0,220].

Ngay cả khi sử dụng nhãn để biết trước có tăng AP hay không rồi chọn P hoặc giữ nguyên theo từng truy vấn, giới hạn tăng của PP là **0,571 [0,424, 0,734]**, với FF là 1,746 [1,340, 2,180]. Đây là cận riêng của các phép chọn giữa hai danh sách đã có. Không thay thứ hạng của hệ báo cáo.

Mức biến đổi thấp cho thấy không thể chuyển trực tiếp kết quả trên thông điệp patch sang CLS. [Đối chứng tiếp](route_mediation-plan.md) hỏi liệu phiếu F có thật sự khác phiếu gốc khi đều chỉ đọc patch và vai trò của phản ứng MLP ở block 12. Kiểm tra khớp ID và biên gốc, mọi tổng AP theo lớp khớp bảng chấm ban đầu. Bootstrap 25 cụm lớp 5.000 lượt seed 42, gallery cố định. Các nhóm dùng chính kết quả sau can thiệp nên quan hệ với chênh AP là mô tả hậu nghiệm.
