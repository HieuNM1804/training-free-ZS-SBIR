# Giao thức kết hợp Baseline 1 với truy hồi ảnh

## Truy vấn và ảnh gallery

Baseline 1 dùng `beta30-text-baseline-v1`. CLIP ViT-B/32 đọc sketch, rồi phép biến đổi đã lưu của baseline chọn 8 trong 601 khái niệm Open Images. Softmax với β = 30 đặt trọng số lên 8 khái niệm này. Biểu diễn text sau biến đổi đầu ra được so với vector ảnh RGB gốc của CLIP. Cả từ điển, trọng số CLIP và các phép biến đổi của baseline đều cố định từ trước đợt này. [Truy vấn gốc](../../docs/results/beta30-text-baseline-v1/reference_query.py) · [Lịch sử chọn baseline](../../docs/results/beta30-text-baseline-v1/summary.json)

Thí nghiệm đặt giả thuyết rằng hai ảnh có điểm text gần bằng nhau vẫn có thể khác nhau về bằng chứng thị giác. Ta chỉ thay cách đọc sketch và photo trong nhánh so ảnh với ảnh. Mỗi ảnh được mã hóa độc lập. Điểm kết hợp dùng cùng một trọng số cho toàn bộ gallery của một truy vấn.

| Tên trong dữ liệu | Cách tạo vector cho sketch và photo |
|---|---|
| `native` | CLS gốc của CLIP cho cả hai phía. |
| `patch` | Tổng đóng góp của 49 patch vào CLS trong block cuối, dùng cho cả hai phía. Attention của từng head đặt trọng số. Các ma trận giá trị, đầu ra và chiếu sang không gian CLIP được dùng ở dạng tuyến tính. |
| `delivery` | Cả hai phía dùng phần vector gốc còn lại sau khi loại thành phần song song với tham chiếu riêng của ảnh. Để tính tham chiếu, giữ attention từ CLS tới chính nó cùng residual và MLP, đồng thời đặt thông điệp từ các patch vào CLS ở block cuối bằng 0. |
| `patch_to_rgb` | Sketch dùng tổng đóng góp patch, photo dùng CLS gốc. |
| `delivery_to_rgb` | Sketch dùng phép chiếu, photo dùng CLS gốc. |

## Các phép so sánh

Cho $t$ là truy vấn text, $u_g$ là vector CLIP gốc của photo, còn $v_q,v_g$ là hai vector của nhánh ảnh. Tất cả là vector đơn vị. Mỗi ứng viên được xếp hạng bằng $(1-w)(t\cdot u_g)+w(v_q\cdot v_g)$. API nối hai khối vector thành một vector 1.024 chiều rồi tính một cosine. Mẫu số $\sqrt{2[(1-w)^2+w^2]}$ chỉ phụ thuộc truy vấn nên cho cùng thứ hạng. Xem [mã suy luận](../../tf_sbir/text_visual_fusion.py).

Ba mức $w$ cố định là 0,25, 0,50 và 0,75. Một đối chứng đặt $w=1-c^2$, với $c$ bằng độ dài của tổng có trọng số các vector từ chia cho tổng có trọng số độ dài của chúng. Nếu 8 từ chỉ về nhiều hướng khác nhau, quy tắc này tăng tỷ trọng ảnh. Hai đối chứng khác loại khỏi vector thị giác của sketch thành phần nằm trong không gian của tám vector từ rồi dùng $w=0,50$ hoặc $w=1-c^2$. Tổng cộng có 30 cấu hình kết hợp, 5 nhánh chỉ ảnh và Baseline 1.

Sau khi chấm seen, các đối chứng bổ sung dùng trọng số thích nghi trung bình trên seen, thay tám từ thực bằng các mục cách 301 vị trí trong cùng từ điển, hoặc dịch vòng 79 tọa độ của vector thị giác của sketch. Những phép thay này đo vai trò của sự thích nghi, nội dung từ và sự tương ứng tọa độ giữa hai phía.

## Chọn cấu hình và chấm điểm

1. Dùng đúng 32 lớp Sketchy seen đã lưu, 64 sketch và 128 photo mỗi lớp. Kiểm tra các lớp này rời toàn bộ lớp của ba tập chấm cuối theo danh sách split. Chọn theo mAP@all, khi hòa dùng P@100, sau đó dùng thứ tự khai báo trong mã. Cấu hình chỉ text cũng được phép thắng.
2. Ghi `lock.json` gồm cấu hình chính, cấu hình tốt nhất của mỗi cách đọc và mỗi nhóm đối chứng, danh sách đầy đủ sẽ chấm, hash bản seen và hash từng file thực thi. Mỗi tiến trình chấm chính thức kiểm tra khóa trước khi đọc nhãn hoặc tính điểm.
3. Dùng toàn bộ gallery của từng split. Sketchy Ext-1 và TU-Berlin dùng mAP@all, P@100. Sketchy Ext-2 dùng mAP@200, P@200 theo KD-SBIR. Thứ tự và checksum đường dẫn từng phía phải khớp Baseline 1 gốc. Baseline 1 và cấu hình chính trên mỗi split chính thức đi qua evaluator tham chiếu ở từng truy vấn. Các đối chứng tính cùng hai phép top-k trên CPU theo lô và đối chiếu với evaluator đó trong mỗi lô.
4. Ước lượng độ bất định bằng 5.000 lần bootstrap ghép cặp theo lớp với seed 42. Mỗi lần lấy mẫu lại toàn bộ lớp và giữ cách lấy trung bình theo truy vấn của benchmark.
5. Sau khi khóa, với mỗi sketch, ghép từng photo đúng lớp với một photo sai lớp ngay phía trên và một photo sai lớp ngay phía dưới theo điểm text. Giữ các cặp có chênh lệch mỗi phía tối đa 0,005 cosine. Trên Sketchy loại photo nguồn cùng mã với sketch khỏi các photo đúng được xét. B1 thắng đúng 50% theo cách dựng. Đo tỷ lệ ảnh đúng có điểm thị giác cao hơn, tính trung bình theo từng truy vấn với 0,5 cho hòa điểm.

Các split chính thức từng được khảo sát ở những lượt nghiên cứu trước, gồm cả quá trình ấn định β của Baseline 1. Tính độc lập với lựa chọn trong đợt này áp dụng cho phần kết hợp mới. [Mã chọn cấu hình](protocol.py) · [Mã chấm](evaluate.py) · [Mã kiểm tra cặp ảnh](diagnose.py)
