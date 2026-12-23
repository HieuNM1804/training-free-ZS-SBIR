# Khi giới hạn xác suất của một tên làm suy yếu bằng chứng đúng

18/12/2026 · Ext‑1 phát triển · research/lexicon-consideration-bound tại e04f01ef40504c31c564b8cfdf6853175ac83488 · T4. [Kế hoạch](choice_bound-plan.md) · [GPU](../../../experiments/ext1_pair_replay/choice_bound.py) · [Dữ liệu](choice_bound.npz) · [CPU](../../../experiments/ext1_pair_replay/choice_bound_report.py) · [Bảng](choice_bound.txt)

**Loại giả thuyết áp trần đồng đều cho từ bổ sung.** Trong số các cặp có đối chứng cùng mức log điểm z, phần bằng chứng vượt trần cao hơn trên photo đúng trung bình 2,273 điểm phần trăm [0,406, 4,953]. Nếu giả thuyết này đúng thì chiều phải ngược lại. Không triển khai MVP hoặc đổi trần.

## Cơ chế được kiểm tra

[Aoki-Sherwood và cộng sự, AAMAS 2024](https://aamas.csc.liv.ac.uk/Proceedings/aamas2024/pdfs/p2129.pdf) phân biệt khả năng một lựa chọn được cân nhắc và khả năng được chọn khi có mặt. Với [mô hình z](refine_measure.md), O có 601 tên, E là 32.520 tên thêm từ chính tokenizer CLIP. Tỷ lệ prior từng tên E so với O là c = 601/32520. Thử diễn giải c như xác suất được cân nhắc của từng tên E, các tên O luôn có mặt. Đây là giả thuyết phản chứng. Softmax của CLIP không tự buộc c phải có ý nghĩa đó.

Với p là posterior và $p_{E,j}^{\downarrow}$ xếp theo xác suất giảm dần trong E, hai cận dưới cho lượng phải chuyển đi là

$$
U=\sum_{w\in E}(p_w-c)_+,\qquad
H=\max_{k\ge0}\left(\sum_{j=1}^k p_{E,j}^\downarrow -1+(1-c)^k\right).
$$

Mỗi tên phải được cân nhắc trước khi được chọn, cho cận U. Nếu sự có mặt của từng tên là độc lập thì cơ hội được chọn của một nhóm k tên không thể lớn hơn cơ hội ít nhất một thành viên có mặt, cho H. Dùng k bằng số tên có p lớn hơn c và bất đẳng thức hợp cho H ≥ U. Hai cận được tính riêng trên từng ảnh với vector CLIP gốc.

| Ảnh | Khối lượng E | U | H | Tỷ lệ H dương |
|---|---:|---:|---:|---:|
| 14.179 sketch |29,33%|0,663%|0,677%|10,08%|
| 17.100 photo |34,25%|3,130%|3,152%|39,28%|
| 2.500 photo nguồn |32,40%|2,916%|2,939%|35,56%|

Giữ đúng nguồn ảnh vẽ, rồi cân đều nguồn, H của photo cao hơn sketch 2,205 điểm phần trăm [0,951, 3,854] và cao hơn ở 21/25 lớp. U cho chênh 2,198. Độ lệch miền vẫn còn ngay trên các ảnh ghép.

## Tác động đến cặp ảnh

Đặt $a_w=\min(1,c/p_w)$ ở E và 1 ở O. Gọi F là phần của tích z có liên quan đến xác suất vượt trần, bằng $1-\sum_w z_{qw}z_{gw}a_{qw}a_{gw}/K(q,g)$. Đo F trước mọi bước phân bổ lại. Giữ nguyên toàn bộ số điểm. [Hai photo sai kẹp cùng log điểm](event_pair.md) bao phủ 59,56% vị trí đúng khi lấy trung bình theo truy vấn. Trên toàn bộ truy vấn có vị trí kẹp, chênh F dương ở 11/25 lớp. Với riêng các từ E, chênh 3,861 điểm phần trăm [1,145, 7,079]. Khi giới hạn vào nửa số truy vấn có khoảng kẹp hẹp hơn, chênh F toàn bộ là 2,790 [−0,058, 6,660]. Chênh F với chính ảnh nguồn đối chiếu 99 nguồn khác là −0,312 [−0,781, 0,064]. Không suy ra nhân quả trên mAP từ các tỷ lệ này.

Trong lượt đầu kiểm tra bất đẳng thức đã thiếu k = 0 khi mọi giá trị khác âm. Sau khi tính cực đại với tập rỗng, đối chiếu trực tiếp mọi tập con của 100 ví dụ nhỏ đạt yêu cầu. Sai số khôi phục tổng từ hai phần O, E ở double dưới 1,24 × 10⁻¹³. Phép đo dùng 25 cụm lớp, bootstrap 5.000 lượt seed 42. Không lấy thêm dữ liệu hoặc thay đổi tiền xử lý ảnh.
