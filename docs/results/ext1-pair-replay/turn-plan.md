# Đưa trục chính của moment sketch về hướng toàn ảnh

MVP duy nhất, nhánh `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Kaggle T4, Sketchy Ext‑1 phát triển, zero-data. Giữ nguyên toàn bộ OpenAI CLIP ViT-B/32, 49 ô, gallery 17.100 hàng, không thêm dữ liệu, text, gradient hay tham số. Không dùng nhãn để tính biểu diễn.

Kế thừa [Lin et al., ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) về moment và căn có dấu. Dùng phiên bản bất đối xứng đã tái lập ở 71,183. Hướng riêng đầu kém vector toàn ảnh 1,618 điểm. Bảo toàn đáp ứng lên vector toàn ảnh khi nén còn thiếu 0,794 điểm. Giả thuyết là thay hướng chính nhưng bảo toàn tương quan giữa các hướng riêng có thể tránh cả hai dạng mất mát. Hai hiệu trên không cộng được. Không có bằng chứng trước rằng phép thay sẽ thành công.

A là ma trận của sketch như root_rank, e là hướng riêng lớn nhất lấy dấu để e·g không âm, g là vector toàn ảnh sketch sau căn có dấu và chuẩn hóa. Đặt K = geᵀ − egᵀ, Q = I + K + K²/(1+e·g). Thay A bằng QAQᵀ, giữ nguyên vector photo p và một điểm duy nhất pᵀQAQᵀp. Phép quay nhỏ nhất giữ phổ và ánh xạ e tới g. Kiểm tra số học, tái lập, đo chi phí và ghi SHA.

Chỉ giữ nếu mAP@all ≥71,39 và cận dưới 95% của chênh AP ghép cặp 5.000 bootstrap theo 25 lớp seed 42 dương so với cả 69,159 và 69,389. Cần thêm cận dưới dương so với 71,183 và so với 70,196 để kết luận cơ chế vượt đối chứng. Nếu trượt loại ngay, không đổi góc hoặc thêm nhánh. Chưa xác lập tính mới của phép quay này trong SBIR.
