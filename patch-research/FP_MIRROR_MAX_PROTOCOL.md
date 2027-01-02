# Lợi thế patch có phụ thuộc vào chiều lệch khỏi FP?

Trong [cặp sát hạng](FP_ORDER_BOUND_RESULTS.md), ảnh đúng hay có patch vượt FP. Kiểm tra liệu đó chỉ là lợi thế của 49 lần thử.

Với FP sketch f và photo g, đặt s = f·g. Lấy M là max giữa s và 49 cosine patch. R làm tương tự sau khi phản chiếu p thành 2(p·f)f − p, giữ nguyên góc và Gram. Thử duy nhất X = M − (R − s), trung bình hai hướng. Tham khảo [cặp đối xứng](https://proceedings.mlr.press/v97/ren19b.html), không giả định CLIP đẳng hướng.

So với FP gốc, FP hai hướng, M, R và (M+R)/2. Kiểm tra ở các cặp liền hạng FP hai hướng. Dừng nếu X không vượt FP hai hướng và M trên cả hai split. [Giao thức chung](GOAL.md), seed 42, 10.000 bootstrap lớp.
