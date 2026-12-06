# Gợi ý sản phẩm cho khách thành viên (Đề D): học máy và học sâu

Pipeline đọc dữ liệu từ PostgreSQL, huấn luyện và so sánh nhiều mô hình gợi ý, đánh giá theo thời gian, và phục vụ gợi ý qua API và hai giao diện demo.

- Bài toán, nhãn, cách chia dữ liệu: `reports/problem-statement.md`
- Kết quả đánh giá chi tiết: `reports/danh-gia-mo-hinh.md` (sinh bằng `python -m src.report`)

## Mô hình được so sánh (cùng tập kiểm tra, cùng metric)

| Nhóm | Mô hình | Ghi chú |
| --- | --- | --- |
| Baseline | `PopGlobal`, `PopSegment` | top bán chạy toàn chuỗi; theo giới tính của bé và mùa |
| Lọc cộng tác | `ItemKNN`, `ALS` (implicit; SVD nếu không cài được) | giảm trọng số theo thời gian |
| Boosting | `LGBMRanker` (LightGBM LambdaRank) | hai tầng: sinh ứng viên từ 4 nguồn (`pop`, `seg`, `knn`, `als`, mỗi nguồn 50 mẫu), rồi xếp hạng lại bằng thuộc tính sản phẩm, khách, giới tính, size, mùa; tối ưu bằng Optuna |
| Deep learning | `TwoTower` (PyTorch) | tháp khách và tháp sản phẩm có thuộc tính; softmax mẫu âm trong batch (Two-Tower là mô hình so sánh riêng, không là nguồn ứng viên của LightGBM) |

Tham số được chọn (`reports/best_config.json`): ItemKNN k=50, τ=120; ALS 32 yếu tố, reg 0,05, alpha 40; Two-Tower dim 32, 30 epoch, τ=0,1; LightGBM `num_leaves`=14, `learning_rate`≈0,0526, `min_child_samples`=16, `colsample_bytree`≈0,966, `reg_lambda`≈0,262, 54 cây.

## Kết quả chính

Tập test, 4.810 khách, K=10, không lọc size (`reports/ket_qua_test.csv`):

| Mô hình | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 | Độ phủ |
| --- | --- | --- | --- | --- | --- |
| PopGlobal | 0,0118 | 0,0458 | 0,0327 | 11,0% | 1,4% |
| PopSegment | 0,0165 | 0,0740 | 0,0464 | 14,9% | 2,4% |
| ItemKNN (k=50, τ=120) | 0,0046 | 0,0192 | 0,0111 | 4,2% | 92,6% |
| ALS (32, reg 0,05) | 0,0104 | 0,0454 | 0,0290 | 9,5% | 17,8% |
| TwoTower | 0,0075 | 0,0334 | 0,0229 | 7,0% | 51,7% |
| **LGBMRanker** | **0,0217** | **0,0994** | **0,0638** | **19,0%** | 19,7% |

Xếp hạng trên validation (NDCG@10, fold cuối): LGBMRanker 0,0609 > PopSegment 0,0594 > PopGlobal 0,0525 > ALS 0,0301 > TwoTower 0,0233 > ItemKNN 0,0106.

**Kiểm định (bootstrap theo cặp khách, 95%)**, LGBMRanker so với:

| Mô hình | Chênh Recall@10 | Khoảng tin cậy | Chênh NDCG@10 | Khoảng tin cậy |
| --- | --- | --- | --- | --- |
| PopSegment | +0,0254 | [0,0190; 0,0321] | +0,0174 | [0,0134; 0,0214] |
| PopGlobal | +0,0536 | [0,0468; 0,0603] | +0,0311 | [0,0270; 0,0351] |
| ALS | +0,0540 | [0,0474; 0,0610] | +0,0347 | [0,0304; 0,0390] |
| TwoTower | +0,0660 | [0,0589; 0,0733] | +0,0409 | [0,0364; 0,0451] |
| ItemKNN | +0,0802 | [0,0732; 0,0870] | +0,0527 | [0,0483; 0,0569] |

Lưu ý khi đọc: trên validation fold cuối, LightGBM chỉ hơn `PopSegment` rất ít (0,0015 NDCG), còn trên test hơn rõ hơn. Test là một khoảng thời gian duy nhất; kết quả không so trực tiếp với bản đầu (chỉ dữ liệu 2025, test 11/2025–01/2026).

**Phân tích lỗi (LGBMRanker, test, `reports/phan_tich_loi.csv`)**

- Theo ngành hàng của mẫu cần đoán (Recall@10): Footwear 0,255; Others 0,196; Bottom 0,089; Dress 0,071; Set 0,070; Top 0,029. Giày dép dễ đoán nhất, áo khó nhất.
- Theo số lần mua trước: 1 lần 0,103; 2 lần 0,109; từ 3 lần 0,093. Khách mua nhiều không được gợi ý tốt hơn, tức tín hiệu cá nhân hóa còn yếu.
- Theo giới tính suy ra: bé trai 0,109; bé gái 0,096; chưa rõ 0,089.
- Theo tuổi ước tính: khoảng 0,096–0,105 ở các nhóm tuổi; nhóm không suy ra được tuổi (119 khách) chỉ 0,028.
- Theo số ngày từ lần mua cuối: nhóm mua trong 30 ngày gần nhất thấp nhất (0,077), nhóm 90–180 ngày cao nhất (0,116). Dòng `nan` (895 khách) có khả năng là khách mua lần cuối cách hơn 400 ngày vì khoảng chia dừng ở 400; nên xác nhận trong `evaluate.py`.
- Trần Recall (tỷ lệ mẫu khách mua nằm trong danh sách ứng viên): 0,849.

**Đặc trưng quan trọng nhất** (gain, `reports/ranker_feature_importance.csv`): `seg_score` 18.135, `seg_norm` 12.171, `seg_rank` 9.731, `lic_aff` 6.025, `group_code` 4.776, `buyers_90d` 4.162. `buyers_30d` có gain 0 và có thể bỏ.

## Các file kết quả trong `reports/`

| File | Nội dung |
| --- | --- |
| `ket_qua_validation.csv`, `ket_qua_test.csv` | chỉ số theo mô hình, nhóm khách (tất cả, mua 2 lần, mua từ 3 lần), có hoặc không lọc size |
| `ket_qua_bootstrap.csv` | chênh lệch và khoảng tin cậy 95% giữa LightGBM và từng mô hình |
| `phan_tich_loi.csv` | Recall theo nhóm khách và ngành hàng, trần Recall |
| `ranker_feature_importance.csv`, `ranker_shap.png` | độ quan trọng đặc trưng và SHAP của mô hình xếp hạng |
| `twotower_loss.csv` | loss theo epoch của Two-Tower |
| `best_config.json` | tham số tốt nhất và NDCG validation của từng cấu hình |
| `vi_du_goi_y.md` | 3 khách ví dụ (2 trúng, 1 trượt) |
| `goi_y_top10.csv` | `customer_id, rank, item, product_name, group_cat, score, source` cho mọi khách mua từ 2 lần |
| `item_kiem_tra_khong_phai_hang_hoa.csv`, `size_chua_quy_doi.csv` | bảng để rà lại mã không phải hàng hóa và size chưa quy đổi |

## Cấu trúc

```text
models/
  README.md  requirements.txt
  app.py               giao diện Streamlit (so sánh mô hình, phân tích lỗi, demo gợi ý)
  web/index.html       trang demo dạng thẻ sản phẩm (phục vụ bởi API)
  src/
    config.py          tham số thí nghiệm (khoảng dữ liệu, ngày chốt, K, lọc size, ...)
    db.py              kết nối PostgreSQL (đọc .env)
    features.py        SQL đọc dữ liệu, loại mã không phải hàng hóa, size -> tuổi, feature mẫu/khách
    split.py           chia theo thời gian, dựng ngữ cảnh cho một ngày chốt, kiểm tra rò rỉ
    metrics.py         Precision/Recall/NDCG/Hit Rate/coverage, bootstrap
    models.py          các mô hình
    train.py           tune -> final -> deploy, log MLflow
    evaluate.py        bootstrap, phân tích lỗi, SHAP, ví dụ cho 3 khách
    report.py          sinh reports/danh-gia-mo-hinh.md
    recommend.py       nạp bundle và gợi ý top-K
    predict_batch.py   top-10 cho mọi khách mua >= 2 lần -> CSV
  api/main.py          FastAPI: /recommend, /health, /demo/*, trang demo ở "/"
  tests/test_leakage.py
```

## Cài đặt và chạy lại toàn bộ pipeline

```bash
cd models
pip install -r requirements.txt
# Tạo file .env (không commit): PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD, PGSCHEMA=masked_data

pytest -q                                   # 1. kiểm tra chống rò rỉ dữ liệu
python -m src.train --stage all --no-cache  # 2. đọc DB, chọn mô hình, đánh giá test, đóng gói  (--quick để chạy thử nhanh)
python -m src.evaluate                      # 3. khoảng tin cậy, phân tích lỗi, SHAP, ví dụ 3 khách
python -m src.report                        # 4. sinh reports/danh-gia-mo-hinh.md
python -m src.predict_batch                 # 5. reports/goi_y_top10.csv
python -m uvicorn api.main:app --port 8000  # 6. API và trang demo web: http://127.0.0.1:8000/
python -m streamlit run app.py              # 7. giao diện Streamlit (cần artifacts/bundle.pkl và reports/)
```

Khoảng dữ liệu đọc vào, các fold validation, tập test và ngày chốt triển khai nằm trong `src/config.py`. Lần đầu `src.train` đọc PostgreSQL và lưu cache vào `data/`; **khi đổi khoảng dữ liệu hoặc khi dữ liệu trong database thay đổi, phải thêm `--no-cache`** (hoặc xóa `data/raw_*.parquet`) để đọc lại. Xem thí nghiệm bằng MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Kết quả tái lập được: cố định seed (`config.SEED = 42`), ngày chốt và lưới tham số nằm trong `src/config.py` và `src/train.py`.

## API và trang demo

```text
GET /                                     trang demo (web/index.html)
GET /recommend?customer_id=C_000123&k=10  API gọn
GET /demo/recommend?customer_id=...&k=10  API giàu thông tin cho trang demo (giá, size, lý do, thời gian suy luận)
GET /demo/samples                         danh sách khách để chọn nhanh
GET /health
GET /docs                                 tài liệu OpenAPI
```

Khách chưa có lịch sử nhận top bán chạy toàn chuỗi (`source = fallback_popularity`). Mặc định có lọc size; thêm `&size_filter=false` để tắt. Trang demo có ô chọn khách, ô nhập mã, thanh kéo số gợi ý và các thẻ sản phẩm; nhãn "lý do" trên thẻ lấy từ đặc trưng của mô hình xếp hạng, là mô tả tín hiệu chứ không chứng minh nguyên nhân. Tên size thật chỉ hiện khi có `data/raw_sku.parquet` (cache sau lần train).

## Chống rò rỉ dữ liệu: cách làm và cách kiểm tra

**Cách làm**

1. Ngày chốt chung cho mọi khách. Huấn luyện, feature, ma trận tương tác, độ bán chạy, tuổi ước tính của bé đều chỉ dùng giao dịch trước ngày chốt.
2. Nhãn là hóa đơn cuối cùng của khách trong kỳ kiểm tra (sau ngày chốt).
3. Mô hình xếp hạng LightGBM học từ nhãn của các fold validation (đều trước ngày chốt test); feature tại ngày test được tính lại chỉ từ dữ liệu trước ngày test.
4. Chọn mô hình và tham số trên validation; test chỉ chạy một lần.
5. Mã không phải hàng hóa và danh mục mẫu "còn bán" cũng chỉ xác định bằng dữ liệu trước ngày chốt.

**Cách kiểm tra**

- `split.assert_no_leakage`: chạy tự động mỗi lần dựng tập dữ liệu (train hoàn toàn trước ngày chốt; khách kiểm tra phải có lịch sử trước ngày chốt).
- `features.item_features` và `features.user_features` có `assert` từ chối đầu vào chứa dòng từ ngày chốt trở đi.
- `tests/test_leakage.py`: thêm dữ liệu tương lai cực đoan (mọi khách mua nhiều mẫu sau ngày chốt) hoặc đảo toàn bộ giao dịch sau ngày chốt, rồi xác nhận feature không đổi.

Hạn chế còn lại: thống kê dùng để rà mã không phải hàng hóa (`SQL_ITEM_STATS`) tính trên toàn bộ dữ liệu trong database (chỉ dùng để loại mã, không ảnh hưởng nhãn), và các thuộc tính danh mục sản phẩm (giá, ngành hàng) là thuộc tính tĩnh của bảng `item`.

## Lọc size và hàng ngừng bán

- `customer.birthday` thiếu 96% nên **tuổi của bé được suy ra từ size đã mua gần đây** (2 hóa đơn gần nhất, cộng thời gian đã trôi qua). Mẫu bị loại nếu khoảng tuổi theo size của mẫu lệch quá xa tuổi ước tính (`SIZE_FILTER_LO/HI` trong `config.py`). Thiếu thông tin thì không loại.
- Quy đổi tên size sang tuổi nằm ở `features.SIZE_RULES`. Các size chưa nhận ra được liệt kê trong `reports/size_chua_quy_doi.csv` (nhiều nhất: `(blank)`, `Free size`, size em bé, `K3`–`K6`, `S/M/L/XL`); bổ sung quy tắc rồi chạy lại.
- Với mô hình tốt nhất, lọc size không cải thiện kết quả (Recall 0,0994 còn 0,0991); với ItemKNN và ALS tăng nhẹ.
- `item.first_date` và `item.lated_date` trống 100% nên "còn bán" được xác định bằng giao dịch trong 60 ngày trước ngày chốt.

## Vấn đề đã biết

- ALS cho kết quả giống hệt ở `reg` = 0,05 và 0,5 trên mọi fold: kiểm tra xem tham số có được truyền đúng hoặc pipeline đang dùng SVD dự phòng (`HAS_IMPLICIT` trong `models.py`).
- Mã giá thấp chưa bị loại tự động và có thể không phải hàng hóa: `97101124` (giá trung bình khoảng 9.956đ, 1.680 hóa đơn), `71120000`, `38800326`, `38800126`, `38800226`, `39000325`; mã `AOPLNUDHM`, `AOPLNAMDHM`, `10002526` ít hóa đơn nhưng số lượng lớn. Nếu xác nhận, thêm vào `NON_MERCH_MANUAL` trong `config.py` rồi chạy lại.
- Đánh giá chỉ offline, trên một khoảng test; chưa có A/B test.

## Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân và cách xử lý |
| --- | --- |
| `AssertionError: train chứa dữ liệu từ ngày chốt trở đi` | Thực tế là `train` rỗng (ngày chốt sớm hơn mọi dữ liệu đã nạp). Kiểm tra khoảng dữ liệu trong `config.py` và `features.py`, xóa cache và chạy `--no-cache` |
| `AttributeError: 'super' object has no attribute 'get_params'` | LightGBM cũ không tương thích scikit-learn mới. Chạy `python -m pip install -U "lightgbm>=4.6"` |
| `KeyError: 'PGUSER'` | Thiếu file `.env` hoặc thiếu biến kết nối |
| `ModuleNotFoundError: No module named 'src'` | Chạy từ thư mục `models/` và dùng `python -m ...` |
| `An Application Control policy has blocked this file` (Windows) | Không chạy file `.exe`; dùng `python -m streamlit run app.py` và `python -m uvicorn ...`, hoặc WSL2 |

## Docker (không bắt buộc)

Chưa đóng gói Docker. Có thể thêm `Dockerfile` chạy `uvicorn api.main:app` sau khi có `artifacts/bundle.pkl`.
