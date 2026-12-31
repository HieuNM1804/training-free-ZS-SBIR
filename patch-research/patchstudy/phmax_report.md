# Cố định một patch sketch và lấy cosine lớn nhất trên từng photo

CLIP ViT-B/32 đóng băng, `training-free.ipynb`, Tesla T4. Mỗi sketch chọn một trong 49 patch có AP cao nhất khi so với FP toàn ảnh của gallery. Nếu bằng AP, lấy chỉ số nhỏ nhất theo thứ tự hàng. Lưu lựa chọn trước khi so với từng photo. Với mỗi cặp, lấy giá trị lớn nhất của 49 cosine giữa vector sketch đã cố định và 49 vector patch photo, rồi xếp hạng toàn gallery. Hai phía dùng cùng phép chiếu FP trên từng token. Không trộn FP hay chọn lại sketch theo photo.

| Sketch và photo | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| FP và FP | 69,16 | 76,85 | 64,69 | 61,53 |
| FP và max 49 | 63,91 | 71,05 | 58,92 | 56,09 |
| Patch oracle và FP | 83,16 | 90,95 | 85,97 | 78,25 |
| Patch oracle và max 49 | 77,01 | 84,41 | 74,04 | 70,77 |

Ext-1 có 14.179 sketch và 17.100 photo. AP giảm ở 10.999 sketch. Chênh lệch mAP −6,15 điểm, khoảng 95% [−8,63, −3,90]. Ext-2 có 12.694 sketch và 12.552 photo. AP giảm ở 10.427 sketch. Chênh lệch −11,93 điểm [−15,33, −8,60]. Bootstrap ghép cặp theo lớp, 10.000 lần, seed 42. Ext-1 không có đồng hạng. Loại 3.332 sketch đồng hạng ở Ext-2 thì mAP@200 vẫn giảm từ 81,02 xuống 66,61.

Việc chọn sketch dùng nhãn và tối ưu cho gallery FP nên có lợi cho mốc FP. Đối chứng dùng FP sketch cũng giảm ở cả hai split. Kết luận chỉ áp dụng cho max cosine trực tiếp với sketch cố định.

Chạy `python -B send.py phmax phmax.py phmax.py` sau khi đã có gallery_fp. Dùng `python -B phmax_status.py` để theo dõi và `python -B phmax_collect.py` để xác minh mã băm và xuất `phmax_summary_1.json`, `phmax_summary_2.json`. Các tệp NPZ theo truy vấn ở runtime Colab.
