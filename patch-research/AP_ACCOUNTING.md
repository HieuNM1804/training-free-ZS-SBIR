# Điểm trung bình và thứ tự ảnh đúng

Phân tích giải thích sau kết quả ở `c1018ade` và `5dded90c`. Không thay phương pháp, không dùng nhãn khi truy hồi thực tế. Chỉ so trên cùng QG với năm hoán vị dùng nhãn đã có.

Với M ảnh đúng và e_r ảnh sai trước ảnh đúng thứ r, AP toàn danh sách bằng

$$AP=\frac{1}{M}\sum_{r=1}^M\frac{r}{r+e_r}.$$

Mỗi nửa đóng góp đúng tổng các hạng của nó chia M. Nửa đầu gồm r đến phần nguyên của M/2. Nửa sau gồm phần còn lại. Phân đôi là quy ước chẩn đoán đối xứng, không dùng để xếp hạng. Đây là thứ tự giữa các ảnh đúng, khác với cắt ở vị trí 200 trong gallery.

Giả thuyết cụ thể là sau khi giữ cùng chiều truy vấn và cùng phép bình phương, điểm đúng trừ điểm sai trung bình vẫn cao hơn với lân cận gốc, nhưng lợi ích AP của hoán vị đến nhiều hơn từ nửa sau. Đo chênh lệch gốc trừ hoán vị trên từng sketch. Đòi khoảng 95% theo lớp của hiệu khoảng cách điểm dương và của đóng góp AP nửa sau trừ nửa đầu âm trên cả hai split. Nếu không, chỉ báo phần phân rã định lượng. Đối chiếu tổng với AP đã công bố ở từng seed. Phân tích hậu nghiệm không xác định nguyên nhân nhân quả, không dùng để chọn siêu tham số. Khoảng theo lớp ghép cặp, 10.000 lần, seed 42. Dữ liệu thăm dò không được xem là kiểm định độc lập.

## Kết quả

Kế hoạch ở `fb52f4ac`. Chênh lệch lấy gốc trừ hoán vị có nhãn, cùng 5 seed từ 42 đến 46. Khoảng cho hiệu nửa sau trừ nửa đầu dùng 10.000 mẫu bootstrap theo lớp, ghép cặp trên cùng truy vấn.

| Split | Nửa đầu | Nửa sau | Tổng thay đổi AP | Hiệu hai nửa [95%] | Tỷ phần của nửa sau |
|---|---:|---:|---:|---:|---:|
| Ext-1 | -0.274 | -1.584 | -1.858 | -1.311 [-2.449, -0.477] | 85.28% |
| Ext-2 | -0.304 | -1.453 | -1.757 | -1.149 [-2.008, -0.452] | 82.69% |

Tổng khớp báo cáo cũ tới 0,000003 điểm. Tỷ phần là tỷ số của hai trung bình có dấu trong phép hoán đổi này. Không suy diễn thành tỷ lệ mọi lỗi truy hồi. Hai nửa có thể chứa các ảnh khác nhau sau đổi thứ tự.

**Chỉ dự đoán về vị trí chênh lệch được ủng hộ trên cả hai split.** Chênh lệch khoảng cách điểm sau bình phương nhân 1.000 là −0,666 [−4,004, 1,719] và +1,006 [0,119, 2,350]. Vì thế không có bằng chứng nhất quán rằng khoảng cách điểm trung bình tốt hơn trong khi thứ tự kém đi. [Ext-1](patchstudy/ce_account_1.json) · [Ext-2](patchstudy/ce_account_2.json)
