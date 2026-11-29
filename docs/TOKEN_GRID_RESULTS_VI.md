# Lưới token lớn hơn trên cache 224: kết quả âm, chưa kiểm tra được mất chi tiết

Pilot trên Kaggle offline hai T4, CLIP ViT-B/32 đóng băng, FP32, không gradient/training. Mỗi split dùng 768 sketch theo seed 42 và toàn gallery. Nội suy positional embedding chỉ diễn ra trong forward; SHA-256 tham số trước/sau trùng nhau.

| Đầu vào | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Native 224, replay FP32 | +0,005 | -0,013 |
| Resize 320, lưới 10×10 | -10,86 | -9,32 |
| Resize 448, lưới 14×14 | -22,78 | -20,46 |

Đã kiểm tra kích thước toàn bộ file sketch: 14.179/14.179 ở Ext-1 và 12.694/12.694 ở Ext-2 đều là **224×224**. Vì vậy nhánh resize trực tiếp và nhánh qua 224 là cùng phép biến đổi. Hai nhánh cho kết quả trùng hoàn toàn, không cung cấp đối chứng độc lập về chi tiết raster.

Kết luận hợp lệ: nội suy ảnh cache và positional embedding không giúp retrieval trong các cấu hình đã thử. **Không kết luận** rằng mất chi tiết trong bước chuẩn bị dữ liệu ban đầu không quan trọng, hoặc mọi phương pháp đọc token dày hơn đều thất bại. Giả thuyết chi tiết raster vẫn chưa được kiểm chứng do thiếu biến thiên đầu vào trong phép thử này.

Native custom forward khớp chính xác với native model trong kiểm tra. Đã đối chiếu 10 hàng số liệu với AP/precision từng truy vấn và checksum nguồn. Các hàng trùng nhau không tính là bằng chứng độc lập. Không chấm TU-Berlin và không phát triển phương án này thành method chính.

Đây là chẩn đoán novelty thấp, không phải FlexiViT hay contribution mới. [Protocol](TOKEN_GRID_PROTOCOL.md) · [Kích thước đầu vào](results/token-grid-identification/remote-snapshot/input-sizes.json) · [Kiểm chứng](results/token-grid-identification/remote-snapshot/verification.json).

Archive SHA-256: `dcb00d8df08ab8bcd132f40a449c064c6ff3dc1a037689fc79a49da92b3cca9b`.
