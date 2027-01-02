# Không giữ cách tách lại token cho từ của sketch

[Thiết kế 01d7e75d](SPELLING_PROTOCOL.md) · [Mã tạo ID](patchstudy/spelling_ids.py) · [Mã hóa 160e385c](patchstudy/spelling_bank.py) · [Đánh giá 77ab5854](patchstudy/spelling_grade.py) · [Kiểm tra](patchstudy/direct_verify.py) · [Bảng chữ](patchstudy/spelling_bank_text.json) · [Ext-1](patchstudy/spelling_grade_1.json) · [Ext-2](patchstudy/spelling_grade_2.json)

**Loại giả thuyết.** Giữ nguyên văn bản nhưng hoàn tác lần ghép BPE cuối rồi lấy trung bình logit với bản gốc ở phía sketch cho 73,71 / 74,21. So FP +4,56 [0,89, 8,02] / +9,52 [3,20, 15,63], thiếu mức tăng 5 điểm ở Ext-1. So P376 −2,73 [−5,62, −0,21] / −1,11 [−6,08, 3,70]. Không có bằng chứng ổn định hơn phép tráo hậu tố cùng độ dài, chênh +2,26 [−0,36, 5,29] / +2,49 [−1,34, 6,62].

| Mã hóa | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Trung bình logit ở sketch|73,715 / 80,408 / 7,384 / 74,548|74,212 / 71,552 / 5,294 / 41,107|
|Chỉ tách ở sketch|63,485 / 68,352 / 10,692 / 97,538|62,886 / 60,113 / 6,294 / 48,241|
|Trung bình xác suất ở sketch|75,551 / 81,893 / 7,335 / 76,341|75,447 / 73,181 / 5,444 / 39,637|
|Chuẩn hóa vector chữ trung bình|73,662 / 80,849 / 7,539 / 85,286|74,707 / 72,198 / 5,428 / 39,861|
|Tráo hậu tố|71,455 / 77,309 / 8,943 / 82,321|71,718 / 69,125 / 7,507 / 55,781|
|Tráo ID từ tách|71,577 / 79,981 / 7,758 / 67,608|72,343 / 69,679 / 5,010 / 37,690|
|Trung bình logit ở photo|74,455 / 79,824 / 7,003 / 73,173|72,467 / 70,399 / 5,759 / 43,986|
|Trung bình logit hai phía|71,471 / 76,124 / 7,469 / 75,212|69,905 / 67,219 / 6,460 / 49,232|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|

Trắng là phần trăm sketch không có ảnh đúng trong 200 kết quả. Không dùng tên lớp khi mã hóa và tính điểm. Với từ vựng cố định, 32.849 chuỗi tách thành hai token và 26 chữ đơn giữ nguyên. Kiểm tra khôi phục byte cho mọi ID. Sau tráo hậu tố còn 106 dòng không đổi kể cả 26 chữ đơn. Cosine trung vị với vector gốc 0,929 sau tách và 0,889 sau tráo. Ảnh và câu không đổi. Biến thể tách không phải mã hóa mặc định của CLIP.

## Chẩn đoán sau chấm

23/25 và 18/21 lớp có một ID đúng tên. Với trung bình logit, 564 / 514 sketch đưa tên đúng vào top 32, đóng góp +0,25 / +0,55 điểm mAP trên toàn tập. 1.059 / 904 lượt rời top 32, đóng góp −0,99 / −1,12. Xét tất cả 3.887 / 4.451 sketch có tên đúng nằm ngoài 32 ban đầu, đóng góp ròng −0,23 / −0,19. Chỉ đo chuyển nhóm, không kết luận nguyên nhân từ việc vượt ngưỡng. Giả sử nhãn cho phép chọn AP cao hơn giữa q gốc và r tách ở mỗi truy vấn, mAP 77,62 / 80,53. Cận này chỉ dùng sau chấm, riêng Ext-1 còn dưới đối chứng hai bản. Không dùng để chọn cách tách tiếp.

## Kiểm chứng

Dùng [BPE-Dropout](https://aclanthology.org/2020.acl-main.170/) làm đối chiếu về nhiều cách tách cùng chữ. Phép thử này xác định, không huấn luyện. Lấy JSON không xuống dòng cuối từ spelling_ids.py bằng json.dumps(ids(),separators=(',',':')).encode(), đặt cạnh spelling_bank.py dưới tên spelling_source.json. SHA-256 3e577017e02d85560fff73f01af2531971122aec53e87a4e9cc640e1cf390a69. Chạy spelling_bank.py rồi spelling_grade.py từ thư mục kết quả với ab_src trên PYTHONPATH, sau ce_language.py và open_encode.py. Giữ mọi ảnh trùng, A100 40 GB qua training-free.ipynb, 9 worker chấm. 95% bootstrap ghép lớp, 10.000 lượt seed 42, chưa hiệu chỉnh nhiều phép thử.

Phát lại bảng chuẩn lệch tối đa 2,39 × 10⁻⁷. Công thức trung bình hình học và trung bình logit lệch dưới 1,22 × 10⁻¹⁴. Đọc lại từ pixel 12 cặp mỗi split, thêm photo đứng đầu có điểm cao hơn, bớt, đảo, lặp và đổi cả sketch trong lô, sai số dưới 1,18 × 10⁻⁶. Kiểm tra KD-SBIR trên 9 hàng lệch dưới 0,000024 điểm mỗi truy vấn. Không dùng TU-Berlin.
