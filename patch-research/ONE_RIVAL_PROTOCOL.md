# Một cách hiểu sai có đủ gây mất 5 điểm?

[P983](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P983/README.md) cho thấy lỗi tập trung theo lớp. Đo AP sau khi đưa một nhóm xuống cuối, giữ thứ tự trong và ngoài nhóm.

Với mỗi sketch, chỉ evaluator được chọn nhóm tốt nhất hoặc giữ nguyên. So một lớp sai, một từ đứng đầu photo trong danh sách 32 từ sketch và một từ thắng khi photo chỉ xét 32 từ đó. Từng photo tự chọn từ. So thêm chọn từ đầu sketch và chọn đều.

Chấm P376 gốc và bốn bản. Nếu cận biết chọn từ không đủ, dừng hướng loại một từ. Chưa đề xuất bộ chọn.
