# Lượng bằng chứng còn lại khi một vị trí mất ảnh hưởng

`research/single-address-evidence` từ `4922e206` · 23/12/2026 · Sketchy Ext‑1 phát triển. [Chẩn đoán](role_evidence23.md) cho thấy xóa tên đúng yếu có hại với Z. [Đối chứng vẽ lại](role_crossquery.md) cho thấy một số lỗi thay đổi theo bản vẽ. Giả thuyết tiếp theo là một vị trí được nhiều head đọc có thể lấn át bằng chứng phân tán cho tên đúng. Một nét quan trọng cũng có thể chỉ nằm ở một vị trí, gây hiệu ứng ngược.

Kế thừa phép bỏ trọng số và chuẩn hóa lại của [Serrano và Smith, ACL 2019](https://aclanthology.org/P19-1282/). Dùng cho một vị trí chung ở 12 head, giữ nguyên phần CLS tự đọc. Từ duy nhất một bộ QKV, tính giải tích 49 thay đổi của tổng có trọng số, truyền qua MLP cuối để lấy cận dưới xác suất từng từ qua mọi thay đổi và trạng thái gốc. Chuẩn hóa một lần. Không xóa pixel, không mask đầu vào, không sửa token truyền qua backbone, không cộng điểm. Chưa khẳng định tính mới. Vị trí ở lớp 12 đã có ngữ cảnh toàn ảnh nên không đồng nhất với nét cục bộ.

Mỗi GPU chạy 1 baseline, giữ nguyên photo. So với chính baseline và đối chứng gán dãy giá trị mới theo thứ tự tên gốc. Giữ nếu tăng ≥4 điểm B1 hoặc ≥1,5 Z ở nhánh tương ứng và CI95 ghép lớp dương so với cả hai đối chứng. Bỏ ngay khi trượt. Chỉ xem tên lớp sau suy luận để đo độ nhạy tên đúng và hai từ kề, đặc biệt ở hạng 11–32. Không điều chỉnh thông số.
