# P144 · Liệu ngữ cảnh cần mở cổng hay cần ghi luôn cường độ vào MLP 10?

Khóa 2026-12-25T08:38:11.9683531+07:00 trước chấm. Ext‑1 đã khảo sát. P113b cho thấy B9 → B10 tăng 26,092 điểm. Từ P143 trên 5.800 sketch đầu, 16,995 điểm AP mất cùng sai ở CLIP, NP và FP mà không có kiểu đảo từ đúng B10 sang sai A11. Trong phần này chỉ khoảng 24% khối lượng còn đúng ở B10. Cần hỏi về việc tiếp nhận tín hiệu từ trước B10. Việc đọc trạng thái sớm bằng FP chỉ là phép dò, không gọi đó là điểm CLIP gốc. Không gán lỗi cho texture hay nền.

Với x sau block 9, a=Attn10(LN1(x)), z=x+a, u=FC10(LN2(x)), v=FC10(LN2(z)), g(t)=sigmoid(1,702t). Thay đúng v·g(v) bằng u·g(v) trên 49 patch, giữ z, bias và CLS. Tính lại toàn bộ block 11, đọc FP cố định ở 12. Một hướng kiểm tra duy nhất, cả hai miền, không tham số. Can thiệp bỏ đúng hạng (v−u)·g(v) tại đầu vào phép chiếu xuống. Nếu ngữ cảnh mở một kênh nhưng patch trước attention không kích kênh đó, nó không thể tự cấp toàn bộ cường độ. u vẫn chứa ngữ cảnh chín block trước và có thể âm. Không suy ra đây là bằng chứng cục bộ thuần khiết. Ảnh và sketch độc lập cùng mã, cosine nguyên trạng.

## Dự đoán và thiết kế

Giữ CLIP, FP, Qproj, P01, Psham. Đối chứng chính là v·g(u) trái vai, u·g(u) tương ứng MLP song song, tráo mức thay đổi cổng giữa các patch trong ảnh rồi khớp góc từ FP. Không chọn cấu hình hậu nghiệm. Đo cùng cơ chế với chỉ sketch, chỉ photo, với đầu NP và CLS. Đo B9, A10, B10, A11 bằng cùng đầu đọc FP. Kiểm tra trung gian ngay sau MLP10 bằng cả hai cách tách. So điểm trên cùng danh sách gốc giữ trùng, chấm KD‑SBIR, một sketch, hai T4 offline. Không đưa bất cứ nhãn hay đo đạc lỗi nào vào encoder.

Với C là cặp sai nghiêm ngặt đồng thời ở CLIP, NP và FP, E ⊂ C là nhóm đúng ngay trước và sai ngay sau MLP10. Phân rã phần còn lại theo B9 và A10. Dùng cùng phép lấy mẫu phân tầng theo từng ảnh đúng ở FP như P143, seed 42. Cân theo phần mất AP, mọi chênh lệch cùng mẫu. Dự đoán H1 trong E, cách giữ cổng phải sửa nhiều hơn cách giữ độ lớn ngay sau MLP và ở đầu ra, vượt đối chứng tráo khớp góc sau block 11, có chênh lệch xác suất sửa so với đảo vai lớn hơn ngoài E trong C. H2 cả hai miền vượt FP, đảo vai, song song và tráo khớp góc trên toàn bảng. Tất cả cận dưới CI95 phải dương, bootstrap ghép 25 lớp 10.000 lượt seed 42. Báo cả sai số mới chính xác, vị trí vào ra và AP theo hạng gốc.

Loại nếu thiếu H1 hay H2, không hơn Psham từ 2 mAP@all, bỏ một lớp đổi dấu, sửa không nhiều hơn hỏng, vào 200 không nhiều hơn ra hoặc đóng góp sau 1000 không dương. Không chuyển tập khi trượt. Không chỉnh hệ số. Báo riêng kiểm tra hòa KD. Đây là thử nghiệm bác bỏ trên Ext‑1, không phải đánh giá độc lập.

Làm rõ 2026-12-25T08:39:58 trước khi chạy. Tráo thay đổi của logit cổng trước sigmoid để giữ miền [0,1]. NPnew tính lại cả query từ CLS sau block 11. Bản nháp 1738c95a chưa chạy, giữ riêng trong thư mục kiểm tra.
