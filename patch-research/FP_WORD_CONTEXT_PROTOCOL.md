# Một từ có được phần còn lại của ô xác nhận?

Với từng từ trong [64 đề cử FP](FP_WORD_COVERAGE_RESULTS.md), tìm ô cho xác suất cao nhất. Bỏ từ ấy khỏi ô và Q, chuẩn hóa lại. Chọn từ có [độ tương đồng Hellinger](https://robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/) cao nhất giữa hai phân bố còn lại, hòa ưu tiên hạng FP. Chấm photo bằng duy nhất xác suất B của từ đó.

So giữ từ, tráo gán ô trong 64, từ đầu FP, P376, FP. Hậu kiểm từ có AP cao hơn trong cặp liền hạng FP ở cả hai nửa, cân bằng chiều cả khi bỏ tên. Dừng nếu không hơn giữ từ hoặc trần chuyển với P376 thiếu 5 trên một split. [Mục tiêu](GOAL.md).
