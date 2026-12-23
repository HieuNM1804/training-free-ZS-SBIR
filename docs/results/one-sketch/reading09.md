# P09 | Tra tiền lệ trước khi nhận một cơ chế

Đã đọc bản gốc, dấu vết tệp ở cuối. Không dùng TU. Mọi phép chọn trong worker.py trên một ảnh duy nhất, không nhận nhãn hoặc điểm từ P08.

- Roth et al., Waffling around for Performance, arXiv:2306.07282 tr. 3, bảng 2: dùng chung mô tả hoặc chữ ngẫu nhiên vẫn có thể giúp classification. Cùng với P08, đây là lý do giữ short:plain và trung bình. Không suy ra shape là nguyên nhân nhờ độ dài. Không dùng GPT hay danh sách lớp.
- Allingham et al., ICML 2023, PMLR 202, thuật toán 1, 2 và (5). ZPE nhận diện thiên lệch khi chọn bằng logit lớn nhất; sử dụng thống kê qua ảnh. sharp là đối chứng entropy của một mẫu, không gọi là chạy ZPE. Không học prior qua truy vấn. Medoid theo sqrt xác suất tương đương tối thiểu tổng khoảng cách Hellinger bình phương, bản thân không mới. Dự đoán riêng là dùng phản ứng với câu phía ảnh trên chính sketch để tìm vai trò chuyển miền. Ablation medoid giữ i, chọn j trong miền photo; opposite đảo hướng, swap dịch j; q_only và p_only giữ lựa chọn một phía.
- Bickford Smith et al., Prediction-Oriented Bayesian Active Learning, arXiv:2304.08151, §4.2: biến ẩn dùng chung và tích các biên. Chỉ dùng để phản biện match3: D−M là tổng hiệp phương sai qua các token. Không đồng nhất với KL toàn bảng của EPIG. Xoay cặp giữ hai biên. Không có quyền ghép ink với light nên chỉ xét 3 hậu tố chung.
- Nguồn toán tử: native_ids, checkpoint và score Z từ role_zsingle.py. Menu kế thừa P08. Chọn trên cùng sketch và bỏ i khi đánh giá câu photo là phép thử của dự án, không tuyên bố tính mới. Đối chiếu thêm docs/PAIRED_PROMPT_HEAD_INTERVENTION.md và docs/named-word-axis-audit.md về thay đổi wording. Không ghép nhiều phương pháp.

epig.pdf: ab490a4879036314df7aa07fa96435bb7622f8b47ecd5663a666720cef5fe114
waffle.pdf: 791111f08f14358a3c047f2a5a2476bd564ae2c5196b92b9fe1870a6fce9e7af
zpe.pdf: 184271b82ae079c482261a780290f2c5cc0bd773738ed3da55348e267775b3c3
