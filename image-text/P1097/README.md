# P1097 | Cố định từ DD đứng đầu ở vế mô tả hình dáng

Trong 512 từ DD, chấm câu a drawing of a X shaped like a Y với Y cố định bằng từ đứng đầu và X là ứng viên. Tên đúng giữ top 32 ở 12,48% / 14,46% số ca sẵn có. Chỉ phục hồi 8/151 và 10/170 ca ở hạng 33–512. Loại.

Hậu kiểm trên mẫu P1066 qua research.ipynb. Không có mAP mới. Dùng collect.py với cache P1066, P1078, P1097 nếu đã chạy. Chạy audit.py --v114 <V114/full1> cùng các P lân cận. Bootstrap lớp 10.000 lần seed 42. Xem plan.md và summary.csv.
