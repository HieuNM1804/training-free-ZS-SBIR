# P389 · Hoán vị lớp để kiểm tra P388

Giữ nguyên các cặp từ và hai nửa gallery, chỉ tráo cột AP của lớp trong cả hai nửa bằng cùng ánh xạ. Chấm chéo các cặp đủ điều kiện như P388. Độ chính xác của ưu tiên từ các lớp khác là 39,717% / 24,874%, thấp hơn cả 39 lần tráo ở mỗi tập, trung bình tráo 47,581% / 57,551%. Kiểm định hoán vị một phía cho p = 0,025 ở mỗi tập, mức nhỏ nhất với 39 lần tráo. Đây là kiểm tra thăm dò. Ở nhóm ngoài 512, p = 0,100 / 0,025. Chưa khẳng định có hiệu ứng ở nhóm sâu trên cả hai tập.

Không dùng để suy luận. Chạy report.py trên đầu ra P289, P301, P302 và bảng P388. Phép đo chỉ xét cặp xuất hiện ở lớp khác và có trọng số. Kết quả không chứng minh một cơ chế nội tại của CLIP và không phải điểm retrieval. Đổi lớp thay cả phân phối trọng số vì dùng chênh AP. Cần kiểm soát trọng số và tần suất quan sát trước khi diễn giải.
