# Biên của những cặp được sửa đã thay đổi bao nhiêu?

Nhánh research/query-shift-identification. Đặt sau [cận theo dấu](gain.md), trước khi đo theo độ lớn. Dùng lại bốn thay đổi ở sketch đã chấm. Giữ hai bảng photo như cũ. Các lớp, nguồn ảnh và thống kê của nhiều sketch chỉ phục vụ phép đo sau khi đã khóa điểm từng cặp. Không thay vector, sửa điểm hay xếp hạng lại theo trung bình. Không đánh giá AP của một thuật toán có tham chiếu.

## Mốc so sánh

[UMFC, NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/file/cf026564af33fed49b911b9532680b9d-Paper-Conference.pdf) ước lượng thiên lệch miền từ dữ liệu không nhãn. [Schrodi và cộng sự, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/4572bc2f514e627914cbe60d0398a2d1-Paper-Conference.pdf) nghiên cứu bất cân xứng thông tin khi huấn luyện CLIP. [One Geometry, Different Outcomes](https://arxiv.org/abs/2609.36101) phân biệt thay đổi thứ hạng với thay đổi khoảng cách trung bình trong truy hồi ảnh và text. Câu hỏi riêng ở đây là với đúng hai photo đã đảo hạng trong truy hồi bằng sketch, dịch chuyển biên quan sát được ở các lớp không liên quan, hoặc ở những nguồn khác cùng lớp, lớn tới đâu so với biên phải vượt.

## Chỉ đo trên các cặp thật sự đổi thứ tự

Xét cặp gồm một photo đúng i thuộc lớp a và một photo sai j thuộc lớp b. Dùng thang điểm của evaluator. Đặt m là điểm i trừ điểm j. Gọi $d=m_{\rm sau}-m_{\rm trước}$. Chỉ xét đảo hạng phân biệt rõ ở cả hai lần chấm. Cặp sửa đúng có $m_{\rm trước}<0$ và $m_{\rm sau}>0$. Cặp mới sai có dấu ngược lại.

- G là trung bình d của 23 lớp truy vấn ngoài a và b. Trong lớp, cho trọng số đều theo 100 nguồn rồi chia đều cho từng sketch của một nguồn. Mốc này không nhìn thấy các sketch thuộc hai lớp của cặp đang xét.
- L là trung bình d trên lớp a ở 50 nguồn thuộc nửa **khác** với nguồn của truy vấn. Tái dùng phân hoạch đã khóa. Mốc L có nhãn, không phải ước lượng có thể sử dụng ở zero-shot.
- Đặt $t=|m_{\rm trước}|$ và $\sigma=\mathrm{sign}(m_{\rm sau})$. Đánh dấu riêng $\sigma G>t$ và $\sigma L>t$. Hòa ở ngưỡng không đủ vượt. Bốn trạng thái là cả hai đủ, chỉ G đủ, chỉ L đủ và cả hai thiếu. Việc một mốc đủ lớn ở những cặp đã đổi không cho biết nó có tạo thêm lỗi ở các cặp còn lại hay không.

Hai tỷ lệ tính riêng với trọng số chi phí cặp được sửa theo hạng cũ và cặp mới sai theo hạng mới như [giao thức trước](flips-protocol.md). Tái lập đủ chi phí từng lớp truy vấn và từng lớp photo sai. Kiểm tra kết quả trên một truy vấn thật của ba lớp bằng cách so sánh từng cặp tường minh. Đối chiếu nhóm L của mỗi truy vấn không chứa nguồn của nó.

## Ngưỡng diễn giải

Cho từng thay đổi ở sketch, với cả hai loại đảo, ước lượng tỷ phần khối lượng G đủ lớn, L đủ lớn và chênh L trừ G. Bootstrap ghép theo 25 lớp truy vấn, 50.000 lượt seed 42, khoảng đồng thời 95% điều chỉnh Bonferroni cho 24 đại lượng. Giữ nguyên các mốc phân tích khi lấy lại mẫu. Khoảng chỉ đo độ nhạy theo lớp truy vấn trên tập phát triển này.

Chỉ nói phần lớn khối lượng vượt ngưỡng theo một mốc nếu cận dưới trên 50%. Chỉ coi có lợi ích thêm từ thông tin cùng lớp nếu cận dưới của chênh L trừ G dương. Nếu ngay cả mốc L có cận trên dưới 50%, ưu tiên phân tích khác biệt giữa các sketch cùng lớp. Không gọi phần chưa vượt là bằng chứng nhận dạng instance. Phép thêm hằng số cố định trước đầu đọc là đối chứng cho tính phi tuyến. Không lấy bất kỳ điểm hoặc ngưỡng nào ở đây làm thành phần của thuật toán.
