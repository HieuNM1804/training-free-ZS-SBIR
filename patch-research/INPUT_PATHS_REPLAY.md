# Kiểm chứng can thiệp tại một vị trí nhận

[Giao thức](INPUT_PATHS_PROTOCOL.md) · [Kết quả](INPUT_PATHS_RESULTS.md)

Cùng nhánh `research/sketch-patch-input-paths`, xuất phát từ `42f2084b`, giao thức ở `2a871d7b`. Tất cả lượt mã hóa và chấm chạy qua notebook `training-free.ipynb` trên một Tesla T4 Google Colab, mỗi lượt encoder nhận một sketch RGB. Khung hình trắng cố định được tạo bằng hằng số. Các vị trí can thiệp của cùng một sketch được xử lý song song, không đọc trạng thái của sketch khác.

## Từ dữ liệu

Chạy [quy trình dựng gallery, vector và nhóm](CORETRIEVAL_REPLAY.md) và tiếp theo [quy trình về cấu trúc nét](INK_ORDER_REPLAY.md) trên nhánh này. Giữ nguyên thư mục kết quả, log và các biến môi trường của các bước trước. Phần tăng thêm cần khoảng 8 GiB đĩa tạm. Mọi mảng vector, đặc trưng và chỉ số truy vấn chỉ nằm trên Colab. Đặt mã nguồn riêng khỏi thư mục đầu ra và giữ assert hoạt động. Thực nghiệm này ghép các tác vụ theo từng split để chồng thời gian đọc file và xử lý. Có thể tái lập tuần tự.

~~~bash
set -eu
python -Bu "$code/ink_toypaths.py"
for job in ink_paths ink_select ink_retrieval ink_effect ink_recheck ink_regret ink_bias
do
    python -Bu "$code/${job}.py" > "${job}.log"
done
~~~

| Bước | Commit | Ext-1 | Ext-2 |
|---|---|---|---|
| [Can thiệp và khôi phục tại 49 vị trí](patchstudy/ink_paths.py) | `6ce3ce85` | [JSON](patchstudy/ink_paths_1.json) | [JSON](patchstudy/ink_paths_2.json) |
| [Lưu điểm và vị trí trước chấm](patchstudy/ink_select.py) | `3f2e18b5` | [JSON](patchstudy/ink_select_1.json) | [JSON](patchstudy/ink_select_2.json) |
| [Truy hồi với vị trí đã lưu](patchstudy/ink_retrieval.py) | `12c2483b` | [JSON](patchstudy/ink_retrieval_1.json) | [JSON](patchstudy/ink_retrieval_2.json) |
| [Tác động tại chính vị trí thắng trên nguồn](patchstudy/ink_effect.py) | `14928a63` | [JSON](patchstudy/ink_effect_1.json) | [JSON](patchstudy/ink_effect_2.json) |
| [Đối chiếu tập hợp, vị trí và evaluator](patchstudy/ink_recheck.py) | `90feb205` | [JSON](patchstudy/ink_recheck_1.json) | [JSON](patchstudy/ink_recheck_2.json) |
| [Phân tích cách chọn sai vị trí](patchstudy/ink_regret.py) | `5012542a` | [JSON](patchstudy/ink_regret_1.json) | [JSON](patchstudy/ink_regret_2.json) |
| [Đối chiếu không chọn theo AP và so điểm trước xếp hạng](patchstudy/ink_bias.py) | `5c2ad8cc` | [JSON](patchstudy/ink_bias_1.json) | [JSON](patchstudy/ink_bias_2.json) |

## Diễn giải mã

- [Bài kiểm tra CPU](patchstudy/ink_toypaths.py) tại `ea9e5d6d` so việc giữ nguyên nhóm ô khi ghép lệch, xử lý hòa và đếm các tập hợp với tính toán bằng NumPy và tập Python.
- `ink_paths` lưu ba trạng thái B, C, P. F tính lại để kiểm tra, sau đó dùng vector gốc đã lưu cho toàn bộ so sánh. Tại mỗi head, thay logit đường chéo bằng tích của query và self key rồi chia tất cả cho 8. Dùng softmax chung 50 phần tử. Tách giá trị ở đường chéo để bảo đảm cộng đúng self value của vị trí nhận. Hàm direct dùng MultiheadAttention gốc trên chuỗi 50 token có thay hàng thật, không dùng đường tắt của phép tính song song.
- Các trường `full`, `a`, `b` trong `ink_select` dùng lần lượt toàn bộ gallery, nửa A, nửa B. Cột `boundary` đếm số danh sách của B, C, P phải xử lý hòa tại ranh giới. Ba cột `zero`, `ties`, `best_pct` theo thứ tự bộ chọn chính, giao thô, ghép lệch. Số lần hòa bao gồm điểm tối đa bằng 0. `drawn` đếm số ô chọn có nét, thêm hai cột gần FP và bộ chọn cũ. Vị trí 0 trong chỉ số dùng cho FP, vị trí 1–49 theo thứ tự trên xuống, trái sang phải. Các danh sách phục vụ phép giao ưu tiên photo có chỉ số nhỏ hơn trong từng gallery khi hòa. Đối chứng chọn bằng gallery giữ nguyên mã gốc [selindex.py](patchstudy/selindex.py) kể cả topk khi lập tập tham chiếu.
- Với `ink_retrieval`, hàng `full` chọn và đánh giá trên toàn gallery. Hàng `ab` và `ba` chọn bằng một nửa và chấm nửa kia. Cột `uniform` là kỳ vọng của việc chọn đều một ô trong 49. Các hiệu `diff` lấy điểm chính trừ từng mốc theo sketch. Các nhóm `miss` dùng hai danh sách QG ở nguồn, không đưa QG vào bộ chọn. Khi chấm tách nửa, `hits3` và `eligible` dùng AP đích trong khi `white_wins`, `chose_white` và `won_white` mô tả khả năng tìm đúng vị trí thắng ở nguồn. `won_white` chấp nhận mọi vị trí trắng tối ưu khi có hòa. `uniform3` trên thang 0–1. Đối chứng `qe` dùng tâm của 200 photo FP sau trừ trung bình và chuẩn hóa theo mã gốc.
- Với `ink_effect`, mỗi hướng giữ các sketch có ô trắng thắng nghiêm ngặt ở nguồn. Lấy ô trắng và ô có nét tốt nhất theo AP nguồn, cố định khi thay đầu vào của từng ô. Hiệu `F-P` trả lời mức giảm AP khi thay riêng tín hiệu CLS bằng tín hiệu của ảnh trắng. `F-C` tương tự cho các patch khác. Mỗi bộ ba gồm trung bình hiệu theo sketch và hai cận 95% của 10.000 bootstrap ghép theo lớp, seed 42. `up` và `down` đếm hiệu dương và âm. `difference_cls` và `difference_peers` so mức giảm ở ô trắng trừ mức giảm ở ô có nét cùng sketch. Không đồng nhất độ lớn hiệu với thông tin độc lập.
- `ink_recheck` so lại 17 sketch mỗi gallery bằng sắp xếp ổn định trên CPU và tập Python. Tái dựng hai vị trí thắng từ các mảng AP, đối chiếu với kết quả can thiệp. Chấm lại toàn bộ thứ tự chính bằng [KD-SBIR](ab_src/tf_sbir/metrics.py), dùng điểm đơn điệu để bảo toàn thứ tự sau phá hòa. `cos_mean_abs` và `cos_max` ghi riêng sai khác trên mẫu dùng trực tiếp cosine, có thể đổi cách phá hòa khi đổi thang điểm.
- [Phân rã hậu kiểm](INPUT_PATHS_REGRET.md) được ghi ở `62182bbb` sau khi thấy tỷ lệ chọn ô trắng ở Ext-1. Dùng AP có sẵn để tính khoảng cách tới trần trong nhóm và trần 49 vị trí. `two` là trần khi nhãn chỉ được chọn giữa hai vị trí dẫn đầu của hai nhóm. `white.rate` và `ink.rate` đo xác suất vị trí đứng đầu theo bộ chọn thắng về AP trước một vị trí khác lấy đều cùng nhóm, điều kiện nhóm có ít nhất hai ô. Mỗi sketch có trọng số như nhau. Hòa AP tính nửa.
- [Đối chiếu chọn mẫu](INPUT_PATHS_BIAS.md) ghi ở `e3714988` sau khi đọc hiệu ứng ở Ext-1. Với mỗi sketch, `white` và `drawn` trung bình trên các vị trí thuộc nhóm, tiếp theo mới lấy trung bình qua sketch. Các nhóm theo bộ chọn dùng đúng chỉ số đã khóa. Chỉ dùng nhãn để chấm. `margin` là 100 lần cosine trung bình tới các photo cùng lớp trừ cosine trung bình tới photo khác lớp. Trong mã, lấy tích vô hướng với hiệu hai vector trung bình, dùng float64. Ba thang đều báo theo thứ tự B, C, P, F.

## Khôi phục sau khi mất phiên

Phiên T4 đầu bị ngắt khi VS Code đang thu các bảng phụ. Chín JSON đã được đối chiếu hàm băm từng tệp lúc tải và lưu lại. Đây là toàn bộ `ink_paths`, `ink_select`, `ink_retrieval` của cả hai split cùng `ink_effect`, `ink_recheck`, `ink_regret` của Ext-1. Phiên mới không còn dữ liệu đĩa tạm. Dựng lại từ RGB và checkpoint gốc trên một T4 mới trong cùng notebook. [Manifest](patchstudy/ink_input_manifest.json) phân biệt chín JSON của phiên đầu với những JSON thu ở phiên sau. Đối với chín tệp cũ, không thể đọc lại log trên máy chủ đã ngắt.

| Bước khôi phục | Commit | Kiểm tra |
|---|---|---|
| [Đọc lại vector qua cùng 11 block](patchstudy/ink_restore.py) | `1f2504b1` | [Ext-1](patchstudy/ink_restore_1.json) và [Ext-2](patchstudy/ink_restore_2.json) |
| [Chọn lại trên ba gallery, chấm 50 hàng](patchstudy/ink_rebuild.py) | `8e86f3c4` | [Ext-1](patchstudy/ink_rebuild_1.json) và [Ext-2](patchstudy/ink_rebuild_2.json) |
| [Tạo lại ba thứ hạng QG của Ext-2 để chia nhóm](patchstudy/ink_qgrestore.py) | `e29d3a59` | [Ext-2](patchstudy/ink_qgrestore_2.json) |
| [Hậu kiểm trên vị trí không chọn theo AP](patchstudy/ink_return.py) | `48dca210` | [Ext-1](patchstudy/ink_return_1.json) và [Ext-2](patchstudy/ink_return_2.json) |
| [Khôi phục các phép đo có điều kiện và kiểm tra KD-SBIR](patchstudy/ink_recover.py) | `ca1d017c` | [Ext-2](patchstudy/ink_recover_2.json) |

Quy trình tuần tự phía trên dùng cho lần chạy từ đầu. Để tái lập riêng thao tác khôi phục trên cùng môi trường, dùng thư mục kết quả mới với `code`, `FP_ROOT`, `FP_CLIP`, `PYTHONPATH` và giới hạn luồng như lần đầu. Các tệp trong thư mục archive chỉ phục vụ kiểm tra tính trùng khớp và đối chiếu nhóm. Không ghi đè log hoặc kết quả của lần chạy gốc.

~~~bash
set -eu
mkdir archive
for name in cr_propose ink_transfer ink_encode ink_paths ink_select ink_retrieval cr_grade cr_qgrank ink_check
do
    cp "$code/${name}_1.json" "$code/${name}_2.json" archive/
done
python -Bu "$code/gallery_fp.py" > gallery_fp.log
for job in ink_restore ink_rebuild ink_qgrestore ink_return ink_recover
do
    python -Bu "$code/${job}.py" > "${job}.log"
done
~~~

Không cần chạy lại các quy tắc bỏ phiếu để phục hồi nhóm khó. Với Ext-2, sau khi thứ tự của QG và QG bỏ từ chi phối khớp hàm băm cũ trên ba gallery, chỉ tái tạo số ảnh đúng trong top K dùng để xác định nhóm. Tệp `ip_groups2.npz` được liên kết trong thư mục mới để các hàm cũ đọc đúng cột kiểm tra số hit bằng 0. Đây là bảng rút gọn, không có những cột khác của lần chấm cũ. Hai tác vụ đọc bảng này chỉ dùng nhãn và điều kiện số hit bằng 0. Tệp khôi phục không được dùng thay bảng cũ ở các phép tính khác. Mỗi lượt chỉ chạy lại hàm chấm đã khóa với nguồn kiểm tra hàm băm được chỉ định cho phiên mới.

## Kiểm tra ngoại tuyến

Bản ghi [SHA-256](patchstudy/ink_input_manifest.json) chứa hàm băm của JSON do GPU ghi trước khi thụt dòng. Từ thư mục `patch-research`, có thể dùng Python chuẩn để đối chiếu các đầu vào, báo cáo và điều kiện dừng từ Git.

~~~bash
python -Bu patchstudy/cr_audit.py
python -Bu patchstudy/ink_audit.py
python -Bu patchstudy/ink_path_audit.py
~~~

Để dựng lại [biểu đồ](patchstudy/ink_input_paths.png) từ bốn báo cáo JSON của hai split, cài Matplotlib và NumPy rồi chạy từ cùng thư mục.

~~~bash
python -Bu patchstudy/ink_plot_paths.py
~~~
