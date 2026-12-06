# Thực tập Lập trình AI 2026: Gợi ý sản phẩm cho chuỗi bán lẻ thời trang trẻ em

Repository của chương trình thực tập năm 2026, nhánh **Lập trình AI**, trên dữ liệu giao dịch bán hàng của một chuỗi bán lẻ thời trang trẻ em (PostgreSQL, schema `masked_data`, dữ liệu từ 01/05/2024 đến 01/11/2026).

**Đề tài (Đề D):** xây dựng mô hình học máy và học sâu gợi ý 10 mẫu sản phẩm (item) cho mỗi khách thành viên có khả năng mua trong lần mua kế tiếp, chỉ dựa trên hành vi mua. Toàn bộ pipeline nằm trong [`models/`](models/): đọc dữ liệu, huấn luyện, đánh giá, dự đoán hàng loạt, API và hai giao diện demo.

## 1. Kết quả chính

Kết quả trên **tập test** (4.810 khách có lịch sử và có mua trong kỳ test), K = 10, không lọc size. Mô hình và tham số được chọn trên 3 fold validation; test chỉ chạy một lần.

| Mô hình | Loại | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Độ phủ |
| --- | --- | --- | --- | --- | --- | --- |
| Bán chạy toàn chuỗi (`PopGlobal`) | Baseline | 0,0118 | 0,0458 | 0,0327 | 11,0% | 1,4% |
| Bán chạy theo giới tính/mùa (`PopSegment`) | Baseline | 0,0165 | 0,0740 | 0,0464 | 14,9% | 2,4% |
| ItemKNN (k=50, τ=120) | Học máy | 0,0046 | 0,0192 | 0,0111 | 4,2% | 92,6% |
| ALS (32 yếu tố, reg 0,05) | Học máy | 0,0104 | 0,0454 | 0,0290 | 9,5% | 17,8% |
| Two-Tower (PyTorch, dim 32) | Học sâu | 0,0075 | 0,0334 | 0,0229 | 7,0% | 51,7% |
| **LightGBM xếp hạng hai tầng** | Boosting | **0,0217** | **0,0994** | **0,0638** | **19,0%** | 19,7% |

Điểm chính:

- LightGBM tốt nhất ở mọi chỉ số chính xác. Recall@10 hơn baseline mạnh nhất (`PopSegment`) khoảng 34% (0,0994 so với 0,0740) và gấp khoảng 2,2 lần baseline toàn chuỗi. Bootstrap theo cặp khách (95%): hơn `PopSegment` +0,0254 Recall [0,0190; 0,0321] và +0,0174 NDCG [0,0134; 0,0214]; mọi khoảng tin cậy so với các mô hình còn lại đều không chứa 0.
- Trên validation fold cuối, LightGBM chỉ hơn `PopSegment` rất sít (NDCG 0,0609 so với 0,0594). Mức hơn trên test lớn hơn trên validation, nên cần đọc thận trọng: test là một khoảng thời gian duy nhất.
- Học sâu (Two-Tower) thua cả hai baseline; loss giảm đều (6,27 xuống 5,19 sau 30 epoch) nên mô hình có học, nhưng không chuyển thành lợi thế gợi ý. Giả thuyết: dữ liệu rất thưa và hành vi mua bị chi phối bởi độ phổ biến, giới tính và mùa. Chưa kiểm chứng riêng từng lý do.
- Trần Recall là 84,9%: phần còn lại là mẫu khách mua nhưng không nằm trong danh sách ứng viên (mẫu mới ra, đã ngừng bán).
- Bộ lọc size theo tuổi của bé không cải thiện mô hình tốt nhất (Recall 0,0994 còn 0,0991), vì nhiều SKU chưa quy đổi được size về tuổi.
- Đặc trưng quan trọng nhất của mô hình xếp hạng: độ phổ biến theo nhóm giới tính/mùa (`seg_score`, `seg_norm`, `seg_rank`), mức khách hay mua nhãn hiệu/ngành hàng (`lic_aff`, `group_aff`), độ lệch tuổi (`age_gap`).

Kết quả này đã được huấn luyện lại sau khi bổ sung dữ liệu 2024 và 2026, và dùng tập test mới; không so trực tiếp với bản đầu (chỉ dùng dữ liệu 2025, test 11/2025–01/2026).

Chi tiết, phân tích lỗi và giải thích mô hình: `reports/danh-gia-mo-hinh.md` và các file CSV trong `reports/`.

## 2. Công nghệ

- Python, PostgreSQL (schema `masked_data`), SQLAlchemy, psycopg2
- pandas, NumPy, SciPy, scikit-learn
- LightGBM (xếp hạng), `implicit` (ALS; tự dùng SVD nếu không cài được), PyTorch (Two-Tower)
- Optuna (tuning), MLflow (theo dõi thí nghiệm), SHAP (giải thích)
- FastAPI (API và trang demo web), Streamlit (giao diện phân tích), pytest (kiểm thử chống rò rỉ dữ liệu)

## 3. Cấu trúc repository

```text
sql/                      Câu truy vấn SQL và các view (tuần 2–3)
sql/tuan-XX.md            Nhật ký thực tập từng tuần
notebooks/
  01_profiling_cleaning.ipynb          Kiểm tra và làm sạch dữ liệu (tuần 4)
  02_eda.ipynb                         Phân tích khám phá dữ liệu (tuần 5)
  03_1 … 03_4 *.ipynb, recsys_lib.py   Bản thử nghiệm đầu tiên (đã được thay bằng models/)
  04_baseline.ipynb                    Baseline và khung đánh giá
models/                   Pipeline chính của đề tài (xem models/README.md)
  src/                    db, features, split, metrics, models, train, evaluate, report, recommend, predict_batch
  api/main.py             FastAPI: /recommend, /health và API cho trang demo
  web/index.html          Trang demo dạng thẻ sản phẩm (mở từ API)
  app.py                  Giao diện Streamlit: so sánh mô hình, phân tích lỗi, demo
  tests/test_leakage.py   Kiểm thử chống rò rỉ dữ liệu
reports/                  Báo cáo, bảng kết quả (CSV) và hình ảnh
```

## 4. Cách chạy

Chi tiết trong [`models/README.md`](models/README.md). Tóm tắt, chạy từ thư mục `models/`:

```bash
cd models
pip install -r requirements.txt
# Tạo file .env (không commit): PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD, PGSCHEMA=masked_data

pytest -q                                          # kiểm thử chống rò rỉ dữ liệu
python -m src.train --stage all --no-cache         # đọc DB, chọn mô hình, đánh giá test, đóng gói
python -m src.evaluate                             # bootstrap, phân tích lỗi, SHAP, ví dụ 3 khách
python -m src.report                               # reports/danh-gia-mo-hinh.md
python -m src.predict_batch                        # reports/goi_y_top10.csv
python -m uvicorn api.main:app --port 8000         # API + trang demo: http://127.0.0.1:8000/
python -m streamlit run app.py                     # giao diện Streamlit
```

Trên Windows, nếu chính sách bảo mật chặn file `.exe`, dùng `python -m ...` như trên hoặc chạy trong WSL2.

## 5. Phương pháp đánh giá

- **Chia theo thời gian với ngày chốt chung T:** huấn luyện chỉ dùng giao dịch trước T; khách kiểm tra có lịch sử trước T và mua trong khoảng sau T; nhãn là các mẫu của hóa đơn cuối cùng của khách trong khoảng đó. Ba fold validation để chọn mô hình, một tập test chạy một lần, mô hình triển khai huấn luyện lại đến ngày chốt cuối cùng. Các mốc ngày nằm trong `models/src/config.py`.
- **Ứng viên:** chỉ mẫu có giao dịch trong 60 ngày trước ngày chốt; loại mẫu khách đã mua (mua lại rất hiếm); loại các mã không phải hàng hóa.
- **Chỉ số:** Precision, Recall, NDCG, Hit rate ở K=10; độ phủ danh mục; độ đa dạng ngành hàng.
- **Kiểm định:** bootstrap theo cặp khách, khoảng tin cậy 95% cho chênh lệch giữa các mô hình.
- **Chống rò rỉ:** `split.assert_no_leakage`, các `assert` trong `features.py` và 5 bài kiểm thử trong `tests/test_leakage.py`.

## 6. Giới hạn và vấn đề đã biết

- Đánh giá hoàn toàn offline trên một khoảng test; mức hơn baseline mạnh nhất khá rõ trên test nhưng sít trên validation fold cuối.
- Tham số `reg` của ALS cho kết quả giống hệt nhau ở hai mức 0,05 và 0,5 trên mọi fold; cần kiểm tra xem tham số có được truyền đúng hoặc pipeline đang dùng SVD dự phòng.
- Một số mã giá thấp chưa bị bộ lọc tự động loại và có thể không phải hàng hóa: `97101124`, `71120000`, `38800326`, `38800126`, `38800226`, `39000325`; ngoài ra `AOPLNUDHM`, `AOPLNAMDHM`, `10002526` có ít hóa đơn nhưng số lượng lớn (có thể là đơn sỉ). Xem `reports/item_kiem_tra_khong_phai_hang_hoa.csv`.
- Hơn 8.500 SKU chưa quy đổi được size về tuổi (chủ yếu `(blank)` 6.842 và `Free size` 1.718); size em bé (`12-18M-10-11kg`...), size giày `K3`–`K6` và `S/M/L/XL` cũng chưa có quy tắc.
- Ngày sinh của bé thiếu 96% nên tuổi chỉ là ước lượng từ size; một tài khoản có thể mua cho nhiều bé. Nhóm khách không suy ra được tuổi có Recall thấp rõ rệt (0,028 so với khoảng 0,10).
- Khách mới (chưa có lịch sử) chỉ nhận gợi ý bán chạy toàn chuỗi.

## 7. Tiến độ

- [x] Tuần 1: thiết lập môi trường, kết nối database và repository.
- [x] Tuần 2–3: hoàn thành bài tập SQL và các view.
- [x] Tuần 4–5: kiểm tra dữ liệu và phân tích khám phá (EDA).
- [x] Tuần 6–9: xây dựng, đánh giá mô hình gợi ý; API, dự đoán hàng loạt và giao diện demo.
- [x] Huấn luyện lại với dữ liệu 05/2024–11/2026 và tập test mới.
- [x] Tuần 10: hoàn thiện báo cáo và tổng kết.

## 8. Bảo mật

Không đưa lên repository: mật khẩu, file `.env`, dữ liệu bán hàng thô, thông tin truy cập database, cache dữ liệu mức khách hàng (`models/data/`) và file mô hình (`models/artifacts/`, chứa danh sách mã khách). Chỉ đưa lên các bảng tổng hợp và hình ảnh trong `reports/`. File `reports/goi_y_top10.csv` chứa mã khách đã che; cân nhắc trước khi công khai.

Gợi ý `.gitignore`:

```gitignore
.env
models/data/
models/artifacts/
models/mlflow.db
*.pkl
*.parquet
__pycache__/
.pytest_cache/
.ipynb_checkpoints/
```

## 9. Nhật ký thực tập

Nhật ký từng tuần được lưu tại `sql/tuan-XX.md`.
