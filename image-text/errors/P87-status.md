P87 Sketchy Ext-1. file:///d%3A/training%20free/2.ipynb

{"kaggle": true, "internet": {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "pid": 50, "aud86": false, "other": false, "gpus": "Tesla T4, 14912, 0\nTesla T4, 14912, 0", "busy": "", "children": []}

2026-12-24T05:52:27.534533+00:00 P87. Ảnh đúng bị xếp sau ảnh sai khi mô tả miền thiếu cụ thể. P08 short:plain tăng 0,646 điểm, CI 95% chứa 0. Chưa biết liệu mô tả nét đơn giản có ích hay chỉ đổi độ dài. Thử drawing/line drawing/simple drawing so với detailed drawing trên từng mẫu ảnh. Dự đoán trên photo gốc, simple hơn detailed và Z về mAP, số ảnh đúng vào trừ ra ở 200 và cặp sửa trừ hỏng khi ảnh đúng sau 200. Bác nếu bất kỳ dấu nào sai hoặc cận dưới chênh AP simple với Z không dương. Chỉ là đối chứng thăm dò. KD CPU, lệch điểm tối đa 1e-6, hạng cố định phải trùng, đảo gallery chỉ chấp nhận khác do hòa chính xác. Bootstrap lớp 10000 seed 42. Không xem TU.
Q0P0 | a drawing of a {word}. | a photo of the {word}.
Q0P1 | a drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q0P2 | a drawing of a {word}. | a photograph of the {word}.
Q0P3 | a drawing of a {word}. | a clear photo of the {word}.
Q0P4 | a drawing of a {word}. | a close up photo of the {word}.
Q1P0 | a sketch of a {word}. | a photo of the {word}.
Q1P1 | a sketch of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q1P2 | a sketch of a {word}. | a photograph of the {word}.
Q1P3 | a sketch of a {word}. | a clear photo of the {word}.
Q1P4 | a sketch of a {word}. | a close up photo of the {word}.
Q2P0 | a line drawing of a {word}. | a photo of the {word}.
Q2P1 | a line drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q2P2 | a line drawing of a {word}. | a photograph of the {word}.
Q2P3 | a line drawing of a {word}. | a clear photo of the {word}.
Q2P4 | a line drawing of a {word}. | a close up photo of the {word}.
Q3P0 | a pencil drawing of a {word}. | a photo of the {word}.
Q3P1 | a pencil drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q3P2 | a pencil drawing of a {word}. | a photograph of the {word}.
Q3P3 | a pencil drawing of a {word}. | a clear photo of the {word}.
Q3P4 | a pencil drawing of a {word}. | a close up photo of the {word}.
Q4P0 | a simple drawing of a {word}. | a photo of the {word}.
Q4P1 | a simple drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q4P2 | a simple drawing of a {word}. | a photograph of the {word}.
Q4P3 | a simple drawing of a {word}. | a clear photo of the {word}.
Q4P4 | a simple drawing of a {word}. | a close up photo of the {word}.
Q5P0 | a rough sketch of a {word}. | a photo of the {word}.
Q5P1 | a rough sketch of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q5P2 | a rough sketch of a {word}. | a photograph of the {word}.
Q5P3 | a rough sketch of a {word}. | a clear photo of the {word}.
Q5P4 | a rough sketch of a {word}. | a close up photo of the {word}.
Q6P0 | a black and white drawing of a {word}. | a photo of the {word}.
Q6P1 | a black and white drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q6P2 | a black and white drawing of a {word}. | a photograph of the {word}.
Q6P3 | a black and white drawing of a {word}. | a clear photo of the {word}.
Q6P4 | a black and white drawing of a {word}. | a close up photo of the {word}.
Q7P0 | a detailed drawing of a {word}. | a photo of the {word}.
Q7P1 | a detailed drawing of a {word}. | a photo of the {word}, as it appears in this particular image shown right here.
Q7P2 | a detailed drawing of a {word}. | a photograph of the {word}.
Q7P3 | a detailed drawing of a {word}. | a clear photo of the {word}.
Q7P4 | a detailed drawing of a {word}. | a close up photo of the {word}.

b66dee344f11767a87ab5cfc50cbb3c3ca04b50ee5a7030d81589000f922db02 /kaggle/working/sq_go87 [140, 141]

2026-12-24T05:54:06.489795+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

2026-12-24T05:54:13.749613+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

Theo dõi mỗi 120 giây PID 41048. Lệnh xem ngay python .review/track87.py --once. Log .review/watch87.log. Mã tại .method-worktrees/paired-context-prompts/docs/results/one-sketch/P87. Kaggle g0 và g1 có thư mục probe, full tự chạy sau probe. Không có cờ Internet, seccomp chặn kết nối từ tiến trình con trước khi nạp evaluator. Lần đầu truyền gói gặp NotebookChanged, đã truyền lại kiểm SHA trước khi chạy.


2026-12-24T05:54:28.249044+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

2026-12-24T05:54:28.266521+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

2026-12-24T05:54:35.325074+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

2026-12-24T05:54:42.071798+00:00 [(140, None, ['offline 140'], None), (141, None, ['offline 141'], None)]

2026-12-24T05:54:48.980355+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:54:56.433165+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:55:03.915421+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:55:11.411547+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:55:17.211068+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:55:25.006095+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:55:33.453974+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:56:34.262880+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T05:58:35.279406+00:00 [(140, None, ['0 A 147'], None), (141, None, ['0 A 146'], None)]

2026-12-24T06:00:36.283217+00:00 [(140, None, ['1 ABA 214'], None), (141, None, ['1 ABA 197'], None)]

2026-12-24T06:02:37.087320+00:00 [(140, None, ['2 BA 260'], None), (141, None, ['2 BA 242'], None)]

2026-12-24T06:04:38.106064+00:00 [(140, None, ['2 BA 260'], None), (141, None, ['3 A 281'], None)]

2026-12-24T06:06:39.181762+00:00 [(140, None, ['3 A 299'], None), (141, None, ['3 A 281'], None)]

2026-12-24T06:08:45.176422+00:00 [(140, None, ['4 A 338'], None), (141, None, ['4 A 320'], None)]

2026-12-24T06:10:46.179691+00:00 [(140, None, ['5 A 374'], None), (141, None, ['5 A 356'], None)]

2026-12-24T06:12:52.189220+00:00 [(140, None, ['5 A 374'], None), (141, 1, ["subprocess.CalledProcessError: Command '['/usr/bin/python3', '-Bu', 'audit/probe.py', '.', 'lock87.json', 'probe']' returned non-zero exit status 1."], '{\n  "numeric_and_fixed": true,\n  "exact_rank_metrics": false,\n  "passed": false\n}')]


### Chẩn đoán trên tập đầy đủ, 24/12/2026

Đánh giá gốc numeric_and_fixed=true, exact_rank_metrics=false, passed=false ở cả hai GPU. Các lần chạy cố định và cô lập A/ABA/BA trùng tuyệt đối. Không nhận kết quả như lượt kiểm định chính thức. Chưa xem điểm full. Lệnh kiểm tra lại .review/review87.py không thêm cờ; dữ liệu trong P87/evidence87g{0,1}.json.

GPU 0, PID 419. 225 kiểm tra, max sai lệch thô 1.21072e-08; không đảo cặp nghiêm ngặt KD. Trên gallery chẵn rồi lẻ, Q6P0 top 200: [282] vào, [339] ra, điểm KD cùng 0.5003481507301331, chênh số ảnh đúng 0, ΔAP@all -2.8610229e-06.

GPU 1, PID 398. 162 kiểm tra, max sai lệch thô 1.25729e-08; không đảo cặp nghiêm ngặt KD. Trên gallery chẵn rồi lẻ, Q5P4 top 200: [263] vào, [201] ra, điểm KD cùng 0.5009481310844421, chênh số ảnh đúng 0, ΔAP@all 0.

2026-12-24T06:14:52.964742+00:00 [(140, 1, ["subprocess.CalledProcessError: Command '['/usr/bin/python3', '-Bu', 'audit/probe.py', '.', 'lock87.json', 'probe']' returned non-zero exit status 1."], '{\n  "numeric_and_fixed": true,\n  "exact_rank_metrics": false,\n  "passed": false\n}'), (141, 1, ["subprocess.CalledProcessError: Command '['/usr/bin/python3', '-Bu', 'audit/probe.py', '.', 'lock87.json', 'probe']' returned non-zero exit status 1."], '{\n  "numeric_and_fixed": true,\n  "exact_rank_metrics": false,\n  "passed": false\n}')]

Thu Dec 24 13:35:01 2026 Stop prompt grid per user; incomplete, no full score.
stop P87 0 419 00 / 14179
2700 / 14179
2800 / 14179
2900 / 14179

stop P87 1 398 00 / 14179
3600 / 14179
3700 / 14179
3800 / 14179

exit 419 -15
exit 398 -15
0, Tesla T4, 8563 MiB, 56 %
1, Tesla T4, 8563 MiB, 18 %

