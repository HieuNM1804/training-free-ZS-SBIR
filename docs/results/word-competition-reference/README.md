# Ảnh seen có báo trước từ nào gây trượt?

[Thử bỏ một từ](../single-word-fragility/README.md) cho thấy hầu hết ca có thể cứu chỉ có đúng một cách cứu. Thử dự báo từ ấy từ các cặp **photo seen** bị đảo hạng bởi độ trùng từ. Dự báo thất bại trong pilot. Với phương pháp chính, bỏ hẳn từ bị dự báo nhiều nhất không cứu được ca trượt nào và cũng không làm hỏng ca trúng nào. Dùng điểm kỳ vọng thay cho bỏ hẳn từ cũng không vượt được các đối chứng.

## Cơ chế và đối chứng

Từng sketch dùng cùng 4.096 ảnh seen cố định không nhãn. Xét mọi cặp mốc i, j mà Gⱼ > Gᵢ > 0 nhưng Sᵢ > Sⱼ, với Sᵢ = Gᵢ Σ p(w)yᵢ(w). Mỗi cặp có trọng số bằng nhau. Chọn w có p(w)yᵢ(w) lớn nhất. Bỏ số hạng w ở cả i và j. Chỉ quy lần đảo hạng cho w nếu S′ᵢ < S′ⱼ. Gọi ρ(w) là tỷ lệ các lần đảo hạng được quy cho w trong tổng số lần đảo. Khối lượng còn lại ứng với giữ nguyên truy vấn. Nếu không có cặp đủ điều kiện thì ρ bằng 0.

Đặt p′(w) = p(w)(1 − ρ(w)). Điểm mới bằng kỳ vọng của điểm chưa chuẩn hóa sau một lần xóa hoặc giữ nguyên. Xếp hạng theo điểm kỳ vọng khác với kỳ vọng của chỉ số trên các bảng xếp hạng. Dùng float64 cho phép trừ. Mỗi ảnh ứng viên được chấm độc lập. Từ điển 601 từ và mọi tham số của hai cấu hình gốc giữ nguyên. [Querybank Normalisation](https://openaccess.thecvf.com/content/CVPR2022/papers/Bogolin_Cross_Modal_Retrieval_With_Querybank_Normalisation_CVPR_2022_paper.pdf) đã nêu giới hạn khi dùng tập tham chiếu không phù hợp. Ở đây mốc nằm ở phía photo và chỉ dùng để sửa trọng số của từng từ trong sketch.

| Xác suất dùng cho phép xóa | B1 × trùng từ gốc, mAP Ext-1 / Ext-2 | Phương pháp chính, mAP Ext-1 / Ext-2 |
|---|---:|---:|
| Giữ nguyên | 73,746 / 72,382 | 76,541 / 75,905 |
| ρ tính trên các lần đảo hạng | 73,756 / 72,399 | 76,531 / 75,868 |
| Bỏ yêu cầu xóa từ phải khôi phục thứ tự | 73,795 / 72,406 | 76,530 / 75,876 |
| Chỉ dùng cặp vốn đã đồng ý, xóa từ làm đổi hạng | 73,756 / 72,393 | 76,538 / 75,922 |
| Tần suất từ đóng góp lớn nhất trên mốc có G dương | 73,823 / 72,465 | 76,537 / 75,927 |
| Tráo G giữa các mốc trước khi tính ρ | 73,763 / 72,411 | 76,531 / 75,891 |
| Theo phân bố p của sketch | 73,760 / 72,532 | 76,492 / 75,948 |

Với phương pháp chính, trung bình tổng ρ là 0,674 / 0,670. Mức đổi mAP là −0,010 [−0,043, 0,017] / −0,037 [−0,110, 0,016]. Số trượt theo điểm kỳ vọng giữ ở 56 / 35. Nếu thực sự rút theo ρ thì kỳ vọng số cứu là 0,19 / 0,13 và số làm hỏng là 0,65 / 0,25. Mốc gợi ý nhiều từ có thể đảo thứ hạng giữa các ảnh seen, nhưng ít trùng với từ làm trượt trên hai gallery này. Chưa tách được ảnh hưởng của phân bố mốc khỏi cách lấy trọng số đều trên cặp. Không chấm TU hoặc dò tham số theo kết quả này.

Hai GPU T4 Kaggle, CLIP ViT-B/32 đóng băng, seed 42. Mã hóa lại đủ 4.096 mốc từ pixel, sai lệch vector thị giác tối đa 1,48 × 10⁻⁶. Chọn 32 sketch mỗi lớp qua quy tắc băm cố định được dùng trước đó. Chấm 800 / 672 sketch trên đủ 17.100 / 12.552 photo, kể cả ảnh trùng. So bộ chấm theo batch với vòng lặp tham chiếu trên 64 dòng đầu mỗi cấu hình. Tệp chẩn đoán có nhãn chỉ được mở sau khi tính điểm xong. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử. Pilot thăm dò trên Sketchy.

[Công thức](../../../tf_sbir/word_competition_reference.py) · [Chương trình](../../../experiments/word_competition_reference/study.py) · [Ext-1](results/competition-sketchy_1.json) · [Ext-2](results/competition-sketchy_2.json)

```powershell
python -m experiments.word_competition_reference.verify
python -m pytest tests/test_word_competition_reference.py -q
```
