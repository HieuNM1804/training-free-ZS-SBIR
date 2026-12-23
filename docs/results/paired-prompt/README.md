# Đổi hướng kiểm tra láng giềng trong truy hồi sketch → photo

23/12/2026 · research/gallery-vote-direction · nền 4922e206 · Kaggle T4, seed 42. Thử nghiệm phát triển trên Sketchy Ext‑1, khóa trước Ext‑2 và TU. Kết quả các phương pháp khác đã từng được xem trên cả ba tập. Không coi đây là bộ kiểm thử kín.

Với một sketch, Z dùng CLIP ViT‑B/32 đóng băng. Đọc 32.875 từ đơn token ở hai mẫu mô tả hình vẽ và ảnh trong `role_zsingle.prompts`, giữ đúng ID token CLIP. Softmax trên 100 lần cosine, lấy tích vô hướng hai phân bố. Không chọn từ bằng lớp test. Từng sketch độc lập. Tìm 256 ảnh đầu theo Z. Mỗi photo tự lấy 256 ảnh gần nó nhất theo cosine CLS, loại chính hàng hiện tại, giữ trùng. Đếm xem bao nhiêu láng giềng trong đó khớp tập 256 kết quả. Cộng vào Z một nửa tổng trọng số khớp chia 256. Trọng số thứ r là 1 − (r−1)/(G−1), G là số ảnh. Chỉ một vòng. Cả gallery đều có thể lên hạng.

Với ma trận kề có hướng W và chỉ báo hàng u của top 256, so sánh uW với uWᵀ. Khi lấy uW, một ảnh hay được chọn có nhiều cơ hội nhận phiếu. Với uWᵀ, tổng khối lượng khả dĩ bằng nhau giữa các ảnh. Dưới tập top 256 ngẫu nhiên đều, kỳ vọng tỷ lệ phiếu ở mỗi ảnh bằng tổng hàng W chia G. Đây là kết quả đại số. Việc đổi hướng cũng đổi thành phần láng giềng. Phép chia theo tổng cột chỉ phục hồi một phần chênh lệch trên Ext‑1 và TU, nên chưa thể quy hết cho độ phổ biến.

| mAP và precision | Z | Phiếu xuôi | Chuẩn hóa cột | Đảo hướng | Δ so Z | Lớp tăng |
|---|---|---|---|---|---|---|
| Ext‑1 all / P100 |75,10 / 80,40|77,37 / 81,70|78,85 / 81,83|81,98 / 82,19|+6,88|25/25|
| Ext‑2 200 / P200 |73,29 / 71,50|73,81 / 72,65|75,07 / 73,78|75,67 / 74,77|+2,38|18/21|
| TU all / P100 |71,62 / 76,87|71,85 / 77,76|74,68 / 79,12|77,52 / 79,82|+5,90|28/30|
## Bằng chứng và giới hạn

Trung bình không trọng số 78,39, Z đạt 73,34. Mỗi giao thức dùng điểm cắt riêng. So z cũ hai từ điển có 78,01 / 74,43 / 74,29, chênh +3,97 / +1,24 / +3,24. z cũ không dùng gallery khi tạo đặc trưng. Đối chứng sạch cho phép đổi hướng là forward1 cùng đầu đọc Z, cùng CLS, cùng điểm khởi tạo và cùng số vòng.

| Chênh mAP ghép lớp [CI95] | Ext‑1 | Ext‑2 | TU |
|---|---|---|---|
| Đảo hướng trừ Z |6,88 [5,30; 8,61]|2,38 [1,36; 3,63]|5,90 [4,31; 7,62]|
| Trừ hướng xuôi |4,62 [3,48; 5,87]|1,86 [−0,40; 4,66]|5,67 [3,56; 8,30]|
| Trừ chuẩn hóa cột |3,13 [2,32; 3,97]|0,59 [−0,89; 2,38]|2,84 [2,05; 3,60]|

Bootstrap ghép theo lớp 5.000 lần, seed 42, giữ gallery. Đây là CI thăm dò, chưa điều chỉnh chọn phương pháp. [Bảng ablation](ablations.md) dùng NumPy trên cache. Bảng trên dùng PyTorch chấm lại từ RGB nên cận bootstrap có thể khác nhẹ. Sai số tối đa so KD-SBIR 2,98e−7. Chênh mAP Ext‑1 giữa cache và RGB dưới 1e−6 điểm. Một lượt viết lại phép nhân cho 126 AP@all chênh tối đa 4e−6 theo thang 0–1, P100 và P200 khớp.

Ext‑1 tăng 4,04 ảnh đúng trong 200 hạng đầu [2,81; 5,33]. Trên thứ hạng đầy đủ, 56,71 ảnh đúng vào và 52,67 ra, +1,39 điểm AP đến hạng 200 và +5,49 sau hạng 200. Chia theo cùng mẫu số AP toàn danh sách. Đồng điểm tại 200 làm cắt danh sách đầy đủ khác gọi topk(200) trên 97 truy vấn Z, tối đa hai ảnh và 0 truy vấn của ứng viên. Dùng topk trực tiếp theo evaluator cho precision.

Không tăng khi dùng trọng số theo hạng thay đếm đều (−0,003 [−0,009; 0,003]). Dùng CLS cho các ảnh thay cosine trên phân bố từ chỉ thêm 0,69 [0,32; 1,06] ở Ext‑1. Tách hai không gian chỉ giải thích một phần nhỏ. Tính mới độc lập còn mở, nhất là khi so với phương pháp láng giềng chung. Lợi thế của hướng truyền so với hai đối chứng trên Ext‑2 chưa chắc chắn. Phép thử không xác lập nguyên nhân do hubness, không suy rộng sang cặp miền khác.

## Đọc tài liệu và quyết định nghiên cứu

Ba cơ chế trực tiếp là bộ mã hóa [CLIP](https://proceedings.mlr.press/v139/radford21a.html), phép đối chiếu thông qua từ theo hướng [FreeDom](https://arxiv.org/abs/2412.03297) và cách cập nhật điểm theo hạng của [Hudson và Smith, ICFRR §3.2](https://arxiv.org/pdf/2303.17703). Z kế thừa từ thí nghiệm nội bộ. Hai phân bố đầy đủ và tích vô hướng khác với truy vấn ghép của FreeDom. Hàng forward1 giữ hướng chỉ số ở (6) của ICFRR nhưng dùng Z, một vòng và K=256 ở cả hai phía trên mọi bộ. Bài gốc khởi tạo bằng âm khoảng cách Euclid và thay K theo bộ. Không mặc định điểm công bố là điểm tái lập. Hàng l210 trong ablation chỉ kiểm tra cách khởi tạo và cập nhật trên CLIP đóng băng.

* [Allingham và cộng sự](https://proceedings.mlr.press/v202/allingham23a.html) cho thấy chọn cách diễn đạt ảnh hưởng đến điểm. Trung bình điều hòa hai phân bố 73,69 so với 75,10. Chỉ đổi photo đạt 75,30. Loại giả thuyết phạt bất đồng ở cả hai miền. Bỏ từ hạng nhất xuất hiện muộn giảm 0,92. Chọn B1 khi bất đồng và B1 có đa số chỉ kích hoạt 1/14.179 lần.
* [Kulesza và Taskar](https://icml.cc/2011/papers/611_icmlpaper.pdf) gợi ý tạo cặp khái niệm đa dạng. Lấy phân bố biên của cặp để chấm photo đạt 75,25, hơn Z 0,15 [−0,20; 0,53]. Dừng vì chưa vượt đối chứng đáng tin cậy.
* [Iscen và cộng sự](https://arxiv.org/abs/1611.05113) gợi ý kiểm tra lan truyền. Trung bình logit trước softmax đạt 78,58, kém chuẩn hóa vector 78,87 và trung bình xác suất 79,21. Phép sau tương đương lan truyền điểm một bước. Khoảng 85% mức tăng AP ở sau vị trí 200. Ép hai hàng khác nhau cùng ủng hộ chỉ thêm 0,0015. Thêm vòng thứ hai đạt 79,69 với trung bình thông thường. Cấu hình gộp 20 ảnh khóa riêng đạt 74,52 và 75,46 trên Ext‑2 và TU. Đây là nguồn gợi ý đặt lại câu hỏi về hướng truyền.
* [QB-Norm](https://arxiv.org/abs/2112.12777) gợi ý đối chứng ảnh có nhiều cơ hội nhận phiếu. Không dùng ngân hàng truy vấn. [Delvinioti và cộng sự](https://www.scitepress.org/Papers/2014/46723/46723.pdf) đã dùng láng giềng chung. Hướng đảo gần tương đương đếm giao hai tập, nên đóng góp khả dĩ là bằng chứng về chiều truyền và lựa chọn không gian trên ZS-SBIR. Không nhận sáng tạo phép đếm giao tập. Không coi Ext‑1 là tập xác nhận độc lập.
* [SeCo-SBIR, bảng 1](https://arxiv.org/pdf/2608.03120) báo mAP 80,6 / 80,0 / 78,7 và precision 87,0 / 77,5 / 84,7. Chênh mAP theo thứ tự Ext‑1, Ext‑2, TU là +1,38 / −4,33 / −1,18. Cùng ViT‑B/32 nhưng SeCo có huấn luyện. Điểm precision ba bộ đều thấp hơn. Chưa thể khẳng định SOTA hoặc tính mới đủ để công bố.

* [ViT-x + ICFRR, bảng 1](https://arxiv.org/html/2303.17703v2) báo 83,6 / 79,0 / 75,4 mAP. ViT-x có huấn luyện và họ dùng kích thước lân cận riêng từng tập. So sánh hướng trên cùng Z trong bảng trên cho phép tách tác dụng tốt hơn so với việc so trực tiếp số khác bài.

## Tái lập

Gói gồm mã chạy RGB và ba báo cáo JSON. Kiểm tra nhanh từ thư mục giải nén bằng `python -X utf8 experiments/paired_prompt/check_results.py`. `ablate.py` và các chẩn đoán dùng cache trong workspace nghiên cứu. Dùng `ablations.md` để đọc các đối chứng khi không có cache. Các script chẩn đoán phụ không cần thiết cho đường chạy RGB.

Kaggle offline, PyTorch 2.11.0+cu130, CUDA T4, torchmetrics, torchvision, tqdm, numpy, opencv-python và Pillow. Cần hai bộ ảnh và checkpoint trong `/kaggle/input/datasets` như `experiments/z_transfer/transfer.py` và `vote_transfer.py`. Dùng thư mục `results` trống. Các file đã ghi sẽ được bảo vệ khỏi ghi đè. Giữ nguyên byte tệp trong ZIP khi giải nén vì khóa kiểm SHA256. Lệnh chạy từ thư mục gốc của gói.

```sh
python -m experiments.paired_prompt.ext1 sketchy_1 23cb0d22777e471316f973836e63555d0a58a4d4e4d114de7116ceda9ac796a0
python -m experiments.paired_prompt.vote_transfer sketchy_2 23cb0d22777e471316f973836e63555d0a58a4d4e4d114de7116ceda9ac796a0
python -m experiments.paired_prompt.vote_transfer tuberlin 23cb0d22777e471316f973836e63555d0a58a4d4e4d114de7116ceda9ac796a0
```

Lệnh đầu dùng cùng cơ chế và khóa, bộ nạp Ext‑1 được bổ sung sau khi có kết quả cache. Lượt RGB chấm bốn chế độ trên mỗi tập. Thời gian trọn lượt 523 / 347 / 334 giây, bộ nhớ GPU đỉnh 6,12 / 4,81 / 7,13 GiB. Mã kiểm chứng dựng ma trận dày G×G, cần cân nhắc chi phí bậc hai nếu mở rộng. Không đo độ trễ từng truy vấn.
