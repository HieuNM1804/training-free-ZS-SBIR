# P308 · Cụm từ sai và thứ hạng ảnh

Chẩn đoán có nhãn. Hai chiều chia nửa gallery, giữ nguyên mọi bản sao trong mỗi nhóm. Sử dụng nhãn để chọn lớp sai có nhiều phiếu nhất trong 32 từ, biết cả lớp đúng để loại khỏi danh sách chọn. Không dùng để suy luận. Trên nhóm hạng >512, trong 200 ảnh đầu, lớp sai này chiếm 40,79% / 34,49% so với 12,98% / 14,66% theo kỳ vọng khi tráo lớp trong cùng nhóm. Các số này đo tỷ trọng trong 200 ảnh, không phải tỷ lệ sketch có lỗi. Tổng hợp hai chiều ở cấp sketch, CI bootstrap cặp theo lớp 10.000 lần, seed 42.

| Can thiệp trên toàn bộ sketch | Ext‑1 nửa gallery | Ext‑2 nửa gallery |
|---|---:|---:|
| DD | 76,278 | 73,972 |
| Xóa từ mạnh nhất của cụm sai | 76,731 | 75,150 |
| Xóa ngẫu nhiên cùng số từ | 75,115 | 72,565 |
| Xóa cả cụm sai | 78,320 | 79,553 |
| Bảo vệ từ đầu rồi tìm và xóa cụm từ các hạng 2–32 | 77,824 | 78,184 |

Can thiệp xóa cụm tăng +2,041 [1,478, 2,659] và +5,581 [3,755, 8,092]. Chưa tách ảnh hưởng của tổng xác suất, xem P311. Ngay trên nhóm tên đúng đã trong 32 từ, hiệu ứng +1,337 / +2,546. Hiệu ứng trên nhóm thiếu tên ở Ext‑2 rất lớn +14,907 nhưng chỉ ba lớp. Không kết luận về khả năng triển khai.

Chạy start308.py wrong308a rồi send512.py, fetch512.py và report512.py. Dữ liệu từ KAGGLE qua training-free.ipynb. Bản batch 192 giữ lại để kiểm toán, không dùng trong báo cáo vì AP DD có sai khác lớn nhất 0,029 và 1,128 điểm theo từng lượt. Dùng lại đúng batch 512 như P302 thì sai khác lớn nhất bằng 0 trên cả hai split. Kiểm tra model, mã băm thứ tự sketch, photo, gallery, tên, số lượng, các nửa, 32 từ và nhãn từng sketch đều khớp. Không dùng AP của hai nửa như mAP benchmark đầy đủ.
