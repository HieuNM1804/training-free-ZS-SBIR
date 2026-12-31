# Patch sketch với FP trên CLIP ViT-B/32, 31/12/2026

Mục tiêu ưu tiên tăng 5 điểm tuyệt đối mỗi split và có đóng góp riêng đủ mới. Đã bỏ ngưỡng 80. Colab T4 trong training-free.ipynb. Từng sketch độc lập, không học tham số, không phản hồi gallery. Hai split đều đã được dùng cho phát triển. Chưa mở TU.

## Toàn bộ truy vấn

| Quy tắc | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| FP |69,159|64,692|
| Patch attention hạng 1 |61,362|56,901|
| Chỉ trừ viền sketch sau block 11 |70,660|67,983|
| Chỉ đổi photo sang trung bình 10 và 11 |70,198|67,423|
| Trừ viền sketch sau 11, photo trung bình |71,400|69,083|
| Trung bình 10 và 11 cả hai phía |69,867|69,050|
| Trung bình cả hai, trừ viền sketch |70,965|70,161|
| Như trên, tráo vị trí 24 ô |70,503|69,395|
| Như trên, thay viền bằng trung bình toàn ảnh |70,468|69,179|
| Như trên, thay viền bằng trọng số bình phương khoảng cách tới tâm |71,015|70,123|

14.179 và 12.694 sketch, gallery 17.100 và 12.552 ảnh. Bản đầu [check.py](check.py) đo hàng kết hợp sau 11 bằng KD-SBIR, bản sau [replay.py](replay.py) đo trực tiếp hàng kết hợp trung bình. Các đối chứng dùng GPU. Sai khác AP trung bình tuyệt đối của hai hàng giữa hai lần chạy dưới 0,0001 điểm. Kiểm tra băm dữ liệu, từ chối batch hai sketch, xen truy vấn khác và đổi thứ tự, lấy tập con, thêm trùng gallery trên truy vấn đầu mỗi split. Các cấu hình chạy riêng, không chọn theo split. [So sánh sau block 11](check_paired.csv) và [trung bình hai block](matched_paired.csv) dùng bootstrap ghép theo lớp, 10.000 lần, seed 42, không hiệu chỉnh đa kiểm định.

## Kết luận đợt đầu

Cấu hình sau block 11 tăng 2,241 / 4,392 so với FP. Khi tính cả hai phía bằng trung bình block 10 và 11, mức tăng là 1,806 / 5,470. Trên Ext-2, riêng đọc trung bình đã tăng 4,359 điểm, nên phần do trừ viền chỉ là 1,111. So với V105 trên Ext-1, cấu hình sau block 11 hơn 0,045 điểm, CI95 từ −1,070 tới 1,262. So với global trên Ext-2, cấu hình trung bình hơn 0,407 điểm, CI95 từ −1,489 tới 2,189. Chưa có bằng chứng đủ mạnh về ưu thế so với các mốc cũ.

Với mỗi head, lấy tổng value có trọng số attention rồi trừ trung bình value tại 24 vị trí ngoài cùng của lưới 7×7. Ghép head rồi dùng phép chiếu FP và chuẩn hóa. Bản trung bình dùng trung bình hai bộ logits trước softmax, trung bình hai bộ value. Photo không trừ viền. Mỗi cấu hình dùng một vector trên mỗi ảnh và một cosine. Xem [mã](matched.py) và [photo](depth.py).

Đúng viền hơn cả 12 đối chứng lấy ngẫu nhiên 24 vị trí cố định, các seed 42 đến 53, trung bình 1,098 / 1,717. Khi nét nằm sát mép, chênh lệch thành 2,970 / 3,764. Nhóm còn lại sau cân bằng theo lớp là 1,094 / 1,532. So với trừ trung bình 49 vị trí, lợi ích toàn tập chỉ còn 0,497 / 0,982. So với trọng số khoảng cách tới tâm, chênh lệch tuyệt đối dưới 0,05 trên cả hai split. Nét sát mép được đo sau chấm bằng lượng mực dương ngoài bán kính Chebyshev 0,97. Đây là liên hệ quan sát, chưa cho thấy nguyên nhân. [Đối chứng](boundary_paired.csv) · [Chi tiết](edge_compare.csv).

## Giới hạn và quyết định

- [Chọn theo độ ổn định](cut2.csv) và [dự đoán nét](witness.csv) đều dưới FP. Hai cơ chế [đọc ngữ cảnh](context.csv) và [giảm trùng giữa các head](occupancy.csv) cũng chưa vượt trừ viền.
- [Chọn theo AP đã biết](depth_oracle.csv) giữa hai độ sâu và có hoặc không trừ viền cho 73,768 trên Ext-1, vẫn thiếu 0,391 điểm để đạt +5. Kết luận chỉ áp dụng cho bốn cấu hình và cùng chỉ mục photo.
- [Trừ một patch](anti_summary.csv) có dư địa khi biết nhãn, nhưng [chọn bằng cosine](subtract_select.csv) còn thua trừ trung bình viền. Kết quả pilot dùng 1.536 sketch mỗi split, seed 42, đủ gallery.
- Giữ trừ viền làm đối chứng. Bằng chứng chưa đủ để coi là đóng góp chính. Ưu tiên cấu hình thay đổi bằng chứng từ các bộ phận trước khi gộp.

## Đối chiếu tiền lệ

- [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588). Phân tích token ít thông tin và token có norm cao trong ViT. Dữ liệu hiện tại chưa chứng minh patch trắng của sketch là register.
- [A Closer Look at the Explainability of Contrastive Language-Image Pre-training](https://arxiv.org/abs/2304.05653). CLIP Surgery đã nghiên cứu đặc trưng dư thừa và attention của CLIP. Cần phân biệt phép trừ trên từng head với loại đặc trưng dư thừa khi giải thích CLIP.

Đây là rà soát ban đầu. Chưa xác nhận tính mới. So sánh trực tiếp giữa các bộ chọn chỉ hợp lệ khi khóa cùng một cách lập chỉ mục photo.

## Kiểm chứng lại

Chạy tại thư mục chứa báo cáo. Các lệnh sau dùng bảng AP đã lưu cùng mã băm, không cần Colab. Tệp replica80_ap.npz nằm ở ../records theo cấu trúc dự án.

```powershell
python -B paired.py check
python -B paired.py matched
python -B depth_oracle.py
python -B edge_compare.py
python -B geometry_compare.py
```

## Mã suy luận và đối chứng bổ sung

Bản [patch_readout.py](patch_readout.py) chỉ cần PyTorch và visual của OpenAI CLIP ViT-B/32 ở float32, eval. Dùng ảnh RGB uint8 HWC 224×224 sau tiền xử lý hình học chuẩn, chưa chuẩn hóa màu. Mỗi ảnh photo và sketch đi qua encoder độc lập.

```python
from patch_readout import encode, retrieve_one
import torch
visual = model.visual.float().eval()
index = torch.stack([encode(visual, im, sketch=False, depth='mid') for im in photos])
scores = retrieve_one(visual, sketch, index, depth='mid')
```

Đổi depth sang `post` riêng ở truy vấn để đo biến thể dùng block 11 bên sketch. [Kiểm tra](verify_patch.py) trên 16 sketch và 8 photo mỗi split, so cả vector lẫn điểm cho từng photo. Sai số tuyệt đối lớn nhất so với bản chạy toàn tập dưới 0,000001 theo [log](verify_patch.log).

- [Phân tích vai trò patch](signed_null.csv) dùng nhãn sau chấm trên mẫu phát triển. Khi patch dùng riêng làm giảm ít nhất 10 AP so với FP, xác suất trừ đúng patch giúp tăng ít nhất 10 AP hơn đối chứng tráo vị trí đối xứng chỉ 0,47 và 1,09 điểm phần trăm. Các cực đại trong [bảng chọn bằng nhãn](signed_role.csv) không dùng khi suy luận.
- [Tương tác nét gần và xa](pair.csv) tại MLP block 11 chỉ cải thiện khoảng 0,05 điểm. Chưa có cơ sở mở rộng. Các đối chứng vị trí, nội suy hai block và trừ viền được giữ làm mốc cho giai đoạn sau.
