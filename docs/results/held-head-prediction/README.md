# Dự đoán được một head có giúp tìm đúng lớp không

Dùng 11 head còn lại của block cuối để dự đoán vector 64 chiều của head đích. Trên Sketchy, phần dự đoán giúp tách lớp khi lấy trung bình trên các cặp. Tuy nhiên, nó cũng kéo một nhóm photo sai lớp tới rất gần truy vấn. Mức giảm mAP đã xuất hiện ngay trước khi chiếu qua ma trận đầu ra attention.

## Cách kiểm tra

I-JEPA học cách dự đoán biểu diễn của vùng đích từ vùng ngữ cảnh. Hình 3–4 và bảng 6–7 cho thấy vai trò của việc chọn ngữ cảnh và đích biểu diễn. Ở đây dùng ý tưởng dự đoán phần bị giữ lại để chẩn đoán các head của CLIP. Mọi token vẫn đi qua 11 block đầu của cùng ảnh. Đích bị loại khỏi phép tính trọng số ở block cuối. Các head có chung đầu vào nên việc giấu head chỉ tách phép đọc cuối. GEM nghiên cứu tự tương đồng của Q, K, V và chuẩn hóa từng token để tránh việc độ lớn của một vài vector quyết định nhóm. SCLIP dùng tương quan để đọc thông tin cục bộ. Các nghiên cứu đó đánh giá định vị hoặc phân đoạn. Ở đây các đối chứng kiểm tra trực tiếp chất lượng xếp hạng ảnh. [I-JEPA, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) · [GEM, mục 3 và bảng 1](https://arxiv.org/html/2312.00878v2) · [SCLIP, mục 3.2 và bảng 2–3](https://arxiv.org/html/2312.01597v2)

Mỗi head cho một vector là tổng value của 49 patch theo attention CLS→patch, trước khi nhân ma trận đầu ra. Trừ vector trung bình của 4.096 photo seen theo từng head. Khi dự đoán head h, cộng cosine của 11 head còn lại với từng mốc, nhân √(64/11) và lấy softmax. Dự đoán là trung bình có trọng số của head h đã trừ trung bình tại các mốc. Hệ số này chuẩn hóa phương sai của tổng nếu coi các hướng 64 chiều là đẳng hướng độc lập. Phần dư bằng giá trị quan sát trừ dự đoán. Mỗi ảnh dùng cùng bộ mốc. Thay riêng vector đích của từng head trên bốn ảnh đầu mỗi miền ở mỗi split cho chênh lệch dự đoán tối đa bằng 0. Sai số lớn nhất khi khôi phục thông điệp patch gốc từ 12 head tính trực tiếp là 6,20 × 10⁻⁶. [Phép dự đoán](../../../tf_sbir/held_head_prediction.py) · [Kiểm tra đầu vào](../../../experiments/held_head_prediction/capture.py)

## Cặp trung bình và những ảnh sai lớp gần nhất

Trên toàn bộ 14.179 / 12.694 sketch, R² so với dự đoán bằng trung bình mốc là 0,187 / 0,209. Trên toàn bộ 17.100 / 12.552 photo, R² là 0,241 / 0,252. Tính cosine trung bình của 12 head sau chuẩn hóa từng head riêng. Sau khi chốt vector, dùng ID trong benchmark để so một photo khác cùng lớp với một photo khác lớp theo phép hoán vị có seed 42. Một sketch thiếu bản vẽ khác cùng nguồn được giữ nguyên trong dữ liệu, bỏ qua khi tính tương phản ghép cặp.

| Vector | Cùng lớp trừ khác lớp, Ext-1 / Ext-2 | Đúng nguồn trừ cùng lớp, Ext-1 / Ext-2 |
|---|---:|---:|
| Quan sát | 0,246 / 0,207 | 0,030 / 0,034 |
| Dự đoán | 0,406 / 0,383 | 0,017 / 0,021 |
| Phần dư | 0,162 / 0,123 | 0,029 / 0,031 |

Khoảng bootstrap 95% theo lớp của chênh lệch tương phản lớp giữa dự đoán và phần dư là [0,162, 0,327] và [0,176, 0,350]. Cả hai phần đều mang thông tin lớp. [Toàn tập Ext-1](results/forecast-sketchy_1.json) · [Toàn tập Ext-2](results/forecast-sketchy_2.json)

Trên pilot 800 / 672 sketch và toàn bộ gallery, thay mẫu hoán vị bằng mọi cặp. So sánh trung bình cosine cùng lớp với trung bình 100 photo sai lớp có điểm cao nhất cho từng truy vấn. Các tập ảnh sai lớp này có thể thay đổi theo cách đọc.

| Cách đọc | Cùng lớp trừ 100 ảnh sai gần nhất, Ext-1 / Ext-2 | mAP@all / mAP@200 |
|---|---:|---:|
| Quan sát, từng head | −0,039 / −0,094 | 58,77 / 56,44 |
| Dự đoán, từng head | −0,338 / −0,324 | 35,31 / 41,97 |
| Phần dư, từng head | −0,031 / −0,077 | 55,44 / 57,31 |
| Quan sát, sau chiếu và chuẩn hóa theo mốc | +0,006 / −0,050 | 65,72 / 65,78 |
| Dự đoán, sau chiếu và chuẩn hóa theo mốc | −0,247 / −0,276 | 31,92 / 42,59 |
| Phần dư, sau chiếu và chuẩn hóa theo mốc | −0,018 / −0,067 | 58,73 / 61,61 |

Viết tích vô hướng giữa hai dự đoán dưới dạng tổng trên mọi cặp mốc i, j. Tách hạng i = j và i ≠ j theo **chỉ số dòng**. Giữ mọi bản trùng nội dung. Hạng i ≠ j đóng góp +0,344 / +0,313 vào độ chênh của 100 photo sai gần nhất so với photo đúng lớp. Khoảng bootstrap tương ứng là [0,272, 0,417] và [0,263, 0,366]. Hạng i = j chỉ đóng góp −0,006 / +0,011. Kiểm chứng với tổng tường minh 4.096² tích mỗi head trên một cặp cho sai số dưới 1,1 × 10⁻⁷. Phép tách cho thấy nhiều mốc có hướng giống nhau có thể gây nhầm lẫn. Việc chọn chung một dòng mốc giải thích ít chênh lệch hơn trên cả hai split. [Điểm theo bước Ext-1](results/geometry-sketchy_1.json) · [Ext-2](results/geometry-sketchy_2.json) · [Tách theo cặp mốc Ext-1](results/collision-sketchy_1.json) · [Ext-2](results/collision-sketchy_2.json)

Khi dùng phần dự đoán để xác định trục phản chiếu trong MLP rồi kết hợp B1, pilot đạt 76,068 / 76,048, thấp hơn đối chứng dùng CLS của chính ảnh đạt 76,252 / 76,053. Cấu hình này dừng ở pilot. [Ext-1](results/prediction-sketchy_1.json) · [Ext-2](results/prediction-sketchy_2.json)
