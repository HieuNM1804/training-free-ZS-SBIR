# Phản chiếu đổi từng ảnh hay chỉ tạo thiên lệch chung?

Đo vector thay đổi d = u′ − u khi phản chiếu ở block cuối, lấy trung bình b trên 4.096 photo seen chưa gắn nhãn theo thứ tự đã khóa. Hai nửa chẵn và lẻ của bộ mốc cho trung bình có cosine 0,99697. Trên photo của hai gallery Sketchy, b giải thích 8,27% / 7,97% năng lượng d và 14,15% / 13,42% biến thiên logit sau khi trừ trung bình qua 601 từ của mỗi ảnh. Đại lượng giải thích đo bằng 1 − Σ‖d − b‖² / Σ‖d‖², mốc so sánh là dịch chuyển bằng 0. Trên sketch, cùng hướng b cho −3,47% / −4,35% năng lượng d.

Ở phép đo sau chỉ thay phía photo, sketch vẫn dùng phản chiếu. Mỗi pilot lấy 32 sketch mỗi lớp và tất cả photo. Tên lớp chỉ dùng cho chọn mẫu chẩn đoán và chấm điểm.

| Vector photo | Ext-1 | Ext-2 |
|---|---:|---:|
| u | 75,9295 | 75,6486 |
| u′, phản chiếu tự tính | 76,2522 | 76,0530 |
| normalize(u + b) | 76,0160 | 75,6741 |
| normalize(u′ − b) | 76,1715 | 76,0519 |
| Giữ góc giữa u và u′, hướng theo b | 76,1371 | 75,8160 |
| Giữ góc đó, hướng theo d − b | 76,1715 | 76,0483 |
| Giữ góc đó, dịch vòng tọa độ b | 75,7372 | 75,5706 |

Chỉ dùng thiên lệch cố định khôi phục được một phần lợi ích của phản chiếu. Khi dùng cosine ảnh–ảnh trực tiếp, cộng chung b cho mọi photo và giữ nguyên độ dài sau cộng chỉ thêm hằng số q·b vào cả hàng. mAP giữ ở 30,198 / 36,110. Với softmax 601 từ, b thêm 601 độ lệch khác nhau. Việc chuẩn hóa lại cũng có thể đổi thứ hạng. Các phép tách song song, vuông góc và kiểm tra độ dài cho sai lệch tối đa 5,25 × 10⁻⁶. [Mã can thiệp](../../../tf_sbir/centered_mlp_response.py) · [Mã đo](../../../experiments/centered_mlp_response/study.py) · [Ext-1](results/centered-sketchy_1.json) · [Ext-2](results/centered-sketchy_2.json)

Phép tách giữa dịch chuyển chung và chuẩn hóa dựa trên câu hỏi trong [One Geometry, Different Outcomes, mục 3.2–4.2](https://arxiv.org/html/2609.36101v1). Ở đây b là tác động trung bình của can thiệp lên MLP trên photo seen. Phép thử giữ góc dùng hướng tiếp tuyến của b tại từng ảnh và góc thực của chính ảnh đó. Vì góc vẫn phụ thuộc ảnh nên phép thử giữ góc chưa cô lập một thiên lệch hoàn toàn cố định. Không có lựa chọn chuyển TU từ pilot này.
