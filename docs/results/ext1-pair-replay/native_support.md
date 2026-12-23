# Thay tập từ trong CLIP gây thay đổi trái chiều giữa các lớp

Sketchy Ext‑1 phát triển, research/native-token-support trên e04f01ef, Kaggle Tesla T4. [Thiết kế](native_support-plan.md) · [Danh sách ID từ tokenizer](../../../experiments/ext1_pair_replay/native_support_bank.py) · [ID](../../../experiments/ext1_pair_replay/native_ids.npy) · [GPU](../../../experiments/ext1_pair_replay/native_support.py) · [Dữ liệu](native_support.npz) · [CPU](../../../experiments/ext1_pair_replay/native_support_report.py) · [Số liệu](native_support.txt)

Giữ nguyên một câu mỗi miền như W0, thang 100 của CLIP, đầu đọc ảnh native, một tích vô hướng giữa hai phân bố. Không dùng nhãn chọn từ. N thay duy nhất danh sách 601 tên bằng mọi token đơn khớp lại đúng từ viết thường a–z trong tokenizer gốc. Hai danh sách có 355 phần tử chung. Đây là phép thay, có cả từ mất lẫn từ được thêm. Nhiều token có thể là từ ghép dang dở hoặc không chỉ vật thể. Không tuyên bố đây là thuật toán mới.

| Đầu đọc | mAP | P@100 |
|---|---:|---:|
| B1 gốc k=601 β=30 | 68,803 | 73,711 |
| W0 601 từ | 74,587 | 76,090 |
| B1 × W0 đã lưu, cùng split | 74,668 | 76,966 |
| N 32.875 từ | 75,101 | 80,403 |

N hơn B1 6,298 [2,152, 11,113] điểm, hơn W0 0,514 [−4,266, 6,291] điểm, có 7/25 lớp tăng. Vẫn kém yêu cầu 1,5 điểm trên mốc zero-data có tên cùng split. Chỉ là đối chứng phát triển. Chưa đo độc lập. Không đem so với mốc trung bình ba tập. Không sử dụng thêm ảnh, TTA hoặc reranking. P@100 và AP dùng toàn gallery giữ trùng, bootstrap 25 lớp truy vấn 5.000 lần seed 42.

## Phát hiện

Trong 8 lớp lệch từ phổ biến nhất ở W0, N tăng 11,147 [−2,899, 26,906] điểm. Trong 17 lớp còn lại, N giảm 4,427 [−6,446, −2,476]. Hiệu giữa hai thay đổi 15,573 [1,460, 31,384]. Không đạt tiêu chí đồng thời đã đặt. Nhóm 8 lớp được phát hiện trước bằng chính W0 trên tập phát triển. Đây là tương tác thăm dò có rủi ro hồi quy về trung bình.

Xác suất cặp đúng có chung ID cao nhất giảm từ 34,48% xuống 12,42%, nhưng xác suất cùng hiện tượng ở cặp sai giảm mạnh hơn từ 0,123% xuống 0,013%. Đây là lưu ý khi dùng sự trùng tên để đánh giá domain gap. Cải thiện tần suất trùng trên cặp đúng chưa bảo đảm tăng mAP. Một số lớp có sự phân mảnh tên, cần kiểm tra chiều thay đổi độ cụ thể trước khi kết luận cơ chế.

## Cận đồng hạng

[Thiết kế](native_ties-plan.md) · [GPU](../../../experiments/ext1_pair_replay/native_ties.py) · [Dữ liệu](native_ties.npz) · [CPU](../../../experiments/ext1_pair_replay/native_ties_report.py) · [Kết quả](native_ties.txt)

Sau bước đổi thang của evaluator, 43,97% và 90,14% vị trí liền kề lần lượt hòa ở W0 và N. Đưa ảnh đúng lên đầu hoặc cuối từng nhóm bằng điểm cho cận mAP [74,5872, 74,5875] và [75,0907, 75,1114]. Hiệu N trừ W0 vẫn nằm trong [0,503, 0,524]. Chỉ dùng hai thứ tự này để kiểm sai số và giữ nguyên kết quả chính thức.
