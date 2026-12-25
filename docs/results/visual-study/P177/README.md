# P177 · Trọng số AP làm giảm chênh lệch đảo hạng giữa photo và sketch

Giả thuyết trọng số AP giải thích phần lớn tương tác còn lại ở P176 bị bác bỏ. Khi dùng cùng mẫu số hạng cho từng ảnh đúng trên bảy cách đọc, chênh lệch photo trừ sketch vẫn dương ở 24/25 lớp. Thay bằng mẫu số riêng mỗi phía vẫn cho cùng kết luận. H3 đạt, H1, H2 và H4 trượt theo kế hoạch. Chưa xác định được phép tính nào trong encoder gây ra chênh lệch này. Phép thử tiếp theo cần phân biệt thay đổi hướng vector với tác động của chuẩn hóa trên cùng bộ ba.

|Thành phần của hiệu tương tác photo trừ sketch|Điểm|CI95 theo lớp|
|---|---:|---:|
|Số cặp với trọng số cố định K|+5,345|[3,627, 7,509]|
|Thay đổi trọng số W|−4,049|[−5,789, −2,706]|
|Tổng C|+1,296|[0,896, 1,743]|
|K khi tách mẫu số hai phía|+5,034|[3,385, 7,144]|
|K sau hạng 1.000 của NP trừ K ở đầu|−1,112|[−1,818, −0,522]|

K và W phụ thuộc vào cách chia. C đo tương tác sau khi cộng các thay đổi vector. Không diễn giải các số này thành mức tăng mAP của một phương pháp. CLIP gốc 30,161 và FP 69,159 mAP@all. Không đổi encoder của P176. Nhãn chỉ dùng sau chấm. Bootstrap ghép 25 lớp, 10.000 lần, seed 42. Ext‑1 phát triển, 14.179 sketch, 17.100 photo gồm bản trùng. Chưa kiểm tra chuyển giao.

Kaggle offline hai GPU. Cả 142 đoạn khớp hai kho đầy đủ. Tái lập 13 cấu hình của P176 từng ID. Sai số tái dựng C tối đa 4,36e−7 theo thang 0–1. Khi đảo gallery, 28 kiểm tra khác bit, sáu lượt đổi vị trí trong top 512, top 100 và 200 giữ nguyên. Sai số AP theo dải hạng tối đa 2,22e−16. Chưa đạt so khớp tuyệt đối. Chỉ dùng để chẩn đoán. Tái kiểm với finish.py và check.py từ gốc workspace có kho evaluator.

[Khóa](plan.md) · [Đối chứng](paired.json) · [Số liệu](decision.json) · [Kiểm tra](validation.json) · [Cơ sở P176](../P176/sources.md)
