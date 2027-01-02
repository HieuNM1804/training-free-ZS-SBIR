# Lớp đúng có trở lại ở patch trước đối thủ mạnh?

Chỉ hậu kiểm. Giữ hai nửa, nhóm từ và đối thủ của [kiểm tra trước](TARGET_AMBIGUITY_RESULTS.md). Mỗi patch sketch đề cử một lớp bằng xác suất trung bình từ đạt trên A. So hợp đề cử với cùng số lớp đầu Q và FP. Đo riêng khi Q trượt cả hai vị trí đầu.

Chọn patch có biên log lớn nhất giữa lớp đúng và đối thủ. So cosine với FP photo trên B, đảo chiều. Đối chiếu dùng lớp dự đoán, tráo đối thủ, chỉ dùng lớp đúng, FP toàn hình. Nếu biết hai lớp vẫn không đạt +5 so FP hoặc không hơn chỉ biết lớp đúng, dừng chọn theo cặp. Không dùng bộ chọn này khi suy luận.
