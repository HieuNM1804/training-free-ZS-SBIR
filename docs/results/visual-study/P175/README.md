# P175 · Độ phân tán logit có tác dụng trái chiều tùy hướng đọc trên photo

Khám phá sau khi chấm. Giữ nguyên value của 49 patch. Tách từng logit đã trừ tâm thành hướng đơn vị và độ dài. Với NP cả hai lấy từ CLS cuối, với FP cả hai lấy từ CLS ban đầu. Đổi riêng hướng (dir), độ dài (scale), hoặc cả hai (fix) ở sketch (Q) hay photo (P). Dùng đúng 14.179 sketch Ext‑1 và 17.100 photo, cosine từng cặp. CI95 ghép theo 25 lớp, 10.000 lượt seed 42.

I = AP(fix) − AP(dir) − AP(scale) + AP(NP). Ở photo, thay độ dài khi còn giữ hướng tự nhiên làm giảm 0,972 điểm, khi đã thay hướng thì tăng 1,036. I bằng +2,008 [1,415, 2,619], dương ở 25 lớp. Ở sketch I bằng +0,006 [−0,362, 0,388]. Hiệu hai phía +2,002 [1,449, 2,597], dương ở 24 lớp. Đây là hiệu của hiệu trên AP, có thể do chuẩn hóa và xếp hạng. Chưa phải tăng so với FP.

|Cấu hình|mAP|@200|Δ so NP [CI95]|Cặp sửa / hỏng|Đúng vào / ra 200|Ra 200 xuống sau 1.000|
|---|---:|---:|---|---:|---:|---:|
|NP|63.739|75.240|·|·|·|·|
|Qdir|65.485|75.941|+1.746 [0.729, 2.893]|1350396934 / 722431781|161739 / 131238|11|
|Qscale|65.118|76.104|+1.379 [0.783, 2.024]|1068842577 / 589479747|135093 / 106059|119|
|Qfix|66.870|76.639|+3.131 [1.614, 4.842]|2118665210 / 971904445|246667 / 190928|166|
|Pdir|65.624|75.872|+1.885 [0.806, 2.887]|2039877427 / 1344004725|330333 / 300815|513|
|Pscale|62.767|75.178|-0.972 [-1.707, -0.232]|1203893351 / 1510729118|260284 / 261950|1069|
|Pfix|66.661|76.245|+2.922 [1.573, 4.270]|2767068954 / 1469340956|393189 / 348219|757|
|Dir|67.182|76.582|+3.443 [1.652, 5.290]|2657039870 / 1477686892|389923 / 331222|718|
|Scale|64.099|76.008|+0.361 [-0.610, 1.317]|1662807645 / 1500416903|319313 / 291589|1332|
|FP|69.159|77.421|+5.420 [3.028, 7.983]|3687939146 / 1714649234|486912 / 395454|1710|

CLIP gốc 30,161, FP 69,159, chênh +38,998 [34,413, 43,853]. Không hàng nào vượt Psham 70,353 đã đo ở P166. H1 và H3 trượt. Phía photo tăng biên trung bình M 0,0308 so với 0,0194 phía sketch, nhưng phân tán giữa lớp sai tăng, bù trừ lợi ích. Đóng góp giữa lớp và trong lớp vào ΔD ở photo lần lượt là −0,200 và +0,056, ở sketch −0,059 và +0,063. D dự báo chiều đổi AP với độ chính xác cân bằng 69,45% và 84,31%. Nhãn chỉ dùng sau chấm. Không dùng D khi suy luận.

Kaggle T4 x2, kiểm tra 142 đoạn khớp cả hai tệp đầy đủ, khớp năm đối chứng P109 từng ID. Khi đảo gallery, 28/198 phép thử có sai khác, trong đó 8 đổi vị trí trong top 512, không thay tập, top 100 và 200 giữ nguyên. Sai số phần AP theo hạng tối đa 2,22e−16. Kiểm tra bit tuyệt đối chưa đạt. Lưu thứ tự KD gốc và mọi bản trùng. Thời gian trung vị đo chung 11 hàng 18,2–18,3 ms, toàn bộ truy vấn riêng lẻ. Chỉ phân tích phát triển. Tái lập bằng launch.py từ P115, pull.py, finish.py, audit.py trên Kaggle với tệp scored175, check.py và interaction.py tại workspace.

[Khóa](plan.md) · [Nguồn](sources.md) · [Cặp](paired.json) · [Hậu kiểm](interaction.json) · [Kiểm tra](validation.json)
