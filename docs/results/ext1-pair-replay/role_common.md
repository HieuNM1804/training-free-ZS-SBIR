# Một thành phần chung vẫn làm lệch thứ hạng khi hai miền dịch cùng nhau

18/12/2026 · `research/word-order-transfer-test` · `4922e206` · phân tích CPU trên [mẫu Ext‑1](cls_vote.npz) của [CLS](cls_vote.md). 1.024 sketch và 1.024 photo, không loại trùng. Thống kê sau truy hồi có nhãn, không được dùng làm mô tả zero-data. Đây là tỷ lệ đúng khi so cặp khác lớp, không phải mAP.

Với mỗi cặp lớp i, j, lấy trung bình đều từng miền trên 23 lớp còn lại, ký hiệu s và p. Đặt h = (s + p)/2, d = (s − p)/2. Với q là sketch, a và b là hai photo khác lớp, so (q − c)ᵀ(a − b). Mọi ảnh đều đã chuẩn hóa L2 trước phép trừ. Nếu cùng trừ h ở cả ba ảnh thì hiệu trên không đổi so với chỉ trừ h ở q, còn hiệu hai tâm s − p giữ nguyên. Nếu dịch đối xứng hai miền về cùng tâm với c = d thì chênh lệch hai tâm bằng 0. Lập luận áp dụng cho tích vô hướng sau dịch, không chuẩn hóa lại photo.

| Phép dò | Tỷ lệ đúng (%) |
|---|---:|
| CLS gốc |77,971|
| Xóa chênh lệch tâm, c = d |80,455|
| Xóa tâm chung, c = h |89,120|
| Cả hai, c = s |91,148|
| c = p |85,270|
| Cận trên c = αd |83,791|
| Cận trên c = αp |86,703|

Mỗi cặp lớp có trọng số bằng nhau. Trong từng cặp, tính đều hai lớp truy vấn, mọi sketch của lớp và mọi cặp photo. Đồng hạng được 1/2. Bootstrap 5.000 lần lấy mẫu lại 25 lớp, seed 42, bỏ cặp trùng lớp, giữ cố định tham chiếu. Chẩn đoán hậu nghiệm.

Cận trên cho phép α thực riêng từng cặp lớp, chọn bằng nhãn trên chính mẫu. Mỗi hiệu điểm là hàm affine theo α. Duyệt theo thứ tự các nghiệm ở cả hai dấu và cộng thay đổi cùng nghiệm một lần. Tại nghiệm, điểm bằng trung bình hai khoảng kề. Vét cạn 1.024 bài toán nhỏ có hòa xác nhận phép tính. Hơn cận d ở 275/300 cặp, +5,329 [3,571, 7,081] điểm phần trăm. Hơn cận p ở 280/300 cặp, +2,416 [1,752, 3,149]. Cận không áp dụng khi α phụ thuộc từng truy vấn, từng photo hay khi đổi độ dài photo sau phép dịch.

## Kiểm soát và giới hạn

- Giữ độ dài nhỏ 0,244 hoặc lớn 0,773 theo từng cặp rồi đổi hướng. Hướng h hơn d tương ứng +1,408 [0,616, 2,092] và +7,115 [5,133, 8,955]. Ở chiều ngược lại, độ dài nhỏ cho −0,879 [−1,438, −0,283]. Không coi h là thành phần phải loại chung cho cả hai miền.
- Trung bình hai thứ tự trừ h và d cho tác dụng +10,921 và +2,256. Khi bỏ bias của LayerNorm cuối ở sketch, tỷ lệ gốc tăng +5,122 và sau trừ tâm sketch chỉ tăng +0,006. Tác dụng h giảm 4,353 và d giảm 0,763. Ngược lại, bỏ affine attention làm giảm 12,123. Chưa thể quy mọi bias trong checkpoint là nhiễu.
- Trên [tâm lớp của toàn Ext‑1](role_geometry.md), chia hai biên đúng của cặp thành trung bình m và nửa hiệu v. Tỉ số RMS(v) trên trung bình m tăng 0,099 [0,021, 0,177] sau MLP với CLS và giảm 0,128 [0,008, 0,291] với z. Cần kiểm tra từng ảnh qua cả hai đầu đọc. Xem [đối chứng thứ tự](role_orderbank.md).

## Tái lập trên dữ liệu đã lưu

Từ thư mục gốc chạy `python -m experiments.ext1_pair_replay.<tên>_report`. Mô-đun cuối dùng `role_geometry.npz`, các mô-đun còn lại dùng `cls_vote.npz`.

- `role_individual` · [Mã](../../../experiments/ext1_pair_replay/role_individual_report.py) · [Kết quả](role_individual.txt)

- `role_common` · [Mã](../../../experiments/ext1_pair_replay/role_common_report.py) · [Kết quả](role_common.txt)

- `role_equalnorm` · [Mã](../../../experiments/ext1_pair_replay/role_equalnorm_report.py) · [Kết quả](role_equalnorm.txt)

- `role_directionbound` · [Mã](../../../experiments/ext1_pair_replay/role_directionbound_report.py) · [Kết quả](role_directionbound.txt)

- `role_centrality` · [Mã](../../../experiments/ext1_pair_replay/role_centrality_report.py) · [Kết quả](role_centrality.txt)

- `role_commonbias` · [Mã](../../../experiments/ext1_pair_replay/role_commonbias_report.py) · [Kết quả](role_commonbias.txt)

- `role_pairgeometry` · [Mã](../../../experiments/ext1_pair_replay/role_pairgeometry_report.py) · [Kết quả](role_pairgeometry.txt)

## Khi chuẩn hóa lại cả hai phía

[Phép đo cosine](../../../experiments/ext1_pair_replay/role_spherical_report.py) · [Kết quả](role_spherical.txt). Cùng quy tắc lấy 23 lớp. Dịch cả hai miền đi h rồi L2 đạt 89,271%, so với 81,534% khi dịch sketch đi d và photo đi −d rồi L2. Chênh +7,737 [5,629, 9,959]. Tâm sau L2 có thể khác tâm trước L2. Quay trực giao hướng s về p trong mặt phẳng hai tâm đạt 79,250%. Đã kiểm tra Gram của từng nhóm sketch trước và sau quay. Chiếu cả hai miền lên phần bù của h rồi L2 đạt 89,380%, so với 82,085% với d. Hiệu +7,294 [5,079, 9,539] và thắng 275/300 cặp lớp. Đây là chẩn đoán, không áp dụng cho thuật toán dùng một ảnh.

## Đối chứng với không gian văn bản của B1

[Phép đo](../../../experiments/ext1_pair_replay/role_axiscontrol_report.py) · [Bảng](role_axiscontrol.txt). Dùng các trục đã có trong `baselines/text601_k8_sum/constants.pt` để chiếu trực giao trên cả hai phía thị giác rồi L2. Trục chung văn bản H chỉ giải thích 8,55% năng lượng của hướng chung ảnh trung bình trên 25 lớp, bốn trục miền D giải thích 2,39%. So với CLS, bỏ H tăng 0,251 [0,131, 0,390], bỏ D giảm 0,087 và bỏ cả hai tăng 0,146 [−0,192, 0,481] điểm phần trăm. Đây là phép dò trên các trục của B1, không phải chạy B1. Không so trực tiếp với mAP.

## Giữ một tham chiếu cố định và tách hướng bias khỏi độ dài

Với cùng hai tâm trên cả 25 lớp, sau L2 chênh lệch giữa dịch theo h và d là +7,862 [5,774, 9,998] điểm phần trăm, thắng 286/300 cặp. Dùng chung tham chiếu loại được thay đổi theo cặp, còn phụ thuộc vào tập mẫu. [Mã](../../../experiments/ext1_pair_replay/role_globalray_report.py) · [Bảng](role_globalray.txt).

Chỉ để kiểm tra hình học, khôi phục đường thẳng chứa bias từ giao hai mặt phẳng tạo bởi CLS có và không có bias LayerNorm cuối. Hai cặp độc lập cho cùng hướng, sai lệch tối đa sau chiếu và L2 là 1,05 × 10⁻⁶ trên 1.024 sketch. Hướng này giải thích 41,72% năng lượng h và 2,21% năng lượng d. Bỏ bias ở sketch đạt 83,093%, chiếu trực giao sketch đạt 82,414% và chiếu cả hai phía đạt 81,045%. Sau khi cố định độ dài phần vuông góc, thay hệ số trên trục bias bằng giá trị trung bình của 23 lớp ngoài cặp đạt 83,059%. Phần biến thiên theo ảnh chỉ đóng góp +0,037 [−0,040, 0,118]. Không dùng hướng khôi phục từ mẫu khi suy luận. [Mã chiếu](../../../experiments/ext1_pair_replay/role_biasray_report.py) · [Bảng](role_biasray.txt) · [Mã tách thành phần](../../../experiments/ext1_pair_replay/role_biascontent_report.py) · [Bảng](role_biascontent.txt).

## Đổi đầu đọc làm đảo dấu kết quả

Dùng 601 vector mỗi phía từ `baselines/text601_k8_sum/raw-text-bank.pt` với softmax của 100 lần cosine và tích vô hướng hai phân bố. Cùng mẫu 1.024 × 1.024 và cùng tâm h cố định. Đây là phép dò từ các vector đã lưu bằng CPU float64. Không phải chạy B1 hay đánh giá z trên toàn tập. Không dùng h để suy luận.

| Can thiệp | Cosine CLS (%) | Qua 601 tên (%) |
|---|---:|---:|
| Gốc |77,971|94,742|
| Trừ h rồi L2 |89,586|93,804|
| Khép hai tâm rồi L2 |81,724|94,693|
| Tắt bias cuối ở sketch |83,093|93,592|

Trừ h rồi L2 làm giảm 0,938 [−1,747, −0,042] điểm ở 601 tên. Chỉ đổi thứ tự gán xác suất +0,015 [−0,636, 0,842], chỉ đổi dãy xác suất −1,336 [−2,015, −0,807]. Tách lại ở logit theo phép dịch và hệ số 1/‖x−h‖. Giữ thứ tự, chỉ nhân hệ số này cho −0,498 [−0,892, −0,154]. Sau dịch, nhân hệ số làm giảm thêm 0,693 [−1,052, −0,383]. Trung vị chuẩn còn 0,507 phía sketch, 0,725 phía photo. Xác suất lớn nhất trung bình của sketch tăng từ 0,361 lên 0,665 sau dịch và L2. Chưa đo độ hiệu chuẩn so với nhãn nên chưa kết luận quá tự tin. Không đề xuất chỉnh nhiệt độ.

- `role_textresponse` · [Mã](../../../experiments/ext1_pair_replay/role_textresponse_report.py) · [Bảng](role_textresponse.txt)

- `role_shiftwords` · [Mã](../../../experiments/ext1_pair_replay/role_shiftwords_report.py) · [Bảng](role_shiftwords.txt)

- `role_wordradius` · [Mã](../../../experiments/ext1_pair_replay/role_wordradius_report.py) · [Bảng](role_wordradius.txt)

## Khi hai lớp đang so sánh không tham gia tính tâm

[Đối chứng](../../../experiments/ext1_pair_replay/role_fixedmass_report.py) · [Bảng](role_fixedmass.txt). Với mỗi cặp, dựng lại h từ đúng 23 lớp còn lại và hoán vị riêng từng ảnh. Điểm gốc là 94,742%. Chỉ đổi các mức xác suất làm giảm 1,248 [−1,924, −0,725] điểm phần trăm. Giữ tất cả các mức xác suất và chỉ chuyển thứ tự cho −0,169 [−0,968, 0,660]. Thay cả hai cho −0,848 [−1,722, 0,034]. Khoảng cuối còn chứa 0. Cùng thay thứ tự hai phía có tương tác +0,636 [0,071, 1,305] so với cộng hai tác dụng đơn. Kết quả này hạ mức tin cậy của kết luận rằng toàn bộ can thiệp làm giảm hiệu quả trên văn bản. Dữ liệu vẫn bác bỏ việc dùng mức tăng thuần ảnh để dự đoán mức tăng qua tên.

## Tiền lệ và cách bác bỏ diễn giải

[Liang và cộng sự, NeurIPS 2022](https://arxiv.org/abs/2203.02053) phân tích hai encoder và khoảng cách giữa các miền biểu diễn. Trong SBIR ở đây sketch và photo đi qua cùng một encoder. Một phép dịch chung bảo toàn hiệu hai tâm trước chuẩn hóa nhưng thay biên xếp hạng. [QB-Norm, CVPR 2022](https://arxiv.org/abs/2112.12777) và [DBNorm, EMNLP 2023](https://arxiv.org/abs/2310.11612) điều chỉnh thiên lệch ảnh ứng viên bằng các tập tham chiếu. Dùng phân bố ảnh khi đo hậu nghiệm không đem lại phương pháp zero-data. [Johnson và cộng sự, ICLR 2023](https://arxiv.org/abs/2210.01883) đã có cơ sở lý thuyết cho kernel cặp dương. Chưa nhận tính mới cho công thức z hay phép trừ tâm.

Điều có thể kiểm tra tiếp là khi ảnh đổi hướng trong không gian CLS, tác dụng lên truy hồi phụ thuộc vào việc thông tin được giữ ở thứ tự khái niệm hay độ tập trung xác suất. Đối chứng mạnh nhất hiện tại là tác động trái dấu của cùng MLP ở [CLS và z](role_geometry.md). Để kiểm tra tính đặc thù của sketch, cần loại yếu tố vai trò truy vấn bằng một phép so cặp cân bằng cả hai chiều trên cùng các ảnh nguồn. Hai hướng phải dùng cùng khối lượng mỗi nguồn. Khi chỉ thấy bất đối xứng ở một chiều, không dùng kết quả để biện minh cho phép sửa riêng miền. Không chấp nhận cách tính tâm trên ảnh đánh giá như một phần đầu đọc mới.
