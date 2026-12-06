"""API gợi ý sản phẩm (FastAPI) kèm trang demo web.

    uvicorn api.main:app --port 8000
    Mở http://127.0.0.1:8000/                         trang demo (thẻ sản phẩm)
    GET /recommend?customer_id=C_000123&k=10           API gốc, gọn
    GET /demo/recommend?customer_id=...&k=10           API giàu thông tin cho trang demo
    GET /demo/samples                                  vài khách mẫu để bấm thử
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from src import config as C
from src import features as F
from src.recommend import Recommender

WEB = Path(__file__).resolve().parents[1] / "web"
COLD_ID = "C_khach_moi"                                   # mã giả để thử trường hợp khách chưa có lịch sử

app = FastAPI(title="Gợi ý sản phẩm cho khách thành viên", version="2.0")
_rec: Recommender | None = None
_sizes: dict | None = None

MODEL_LABEL = {"LGBMRanker": "LightGBM xếp hạng hai tầng", "ItemKNN": "ItemKNN", "ALS": "ALS", "TwoTower": "Two-Tower",
               "PopSegment": "Bán chạy theo giới tính/mùa", "PopGlobal": "Bán chạy toàn chuỗi"}


def get_rec() -> Recommender:
    global _rec
    if _rec is None:
        try:
            _rec = Recommender()
        except FileNotFoundError:
            raise HTTPException(503, "Chưa có artifacts/bundle.pkl. Chạy: python -m src.train --stage all")
    return _rec


def label(name) -> str:
    return next((v for k, v in MODEL_LABEL.items() if str(name).startswith(k)), str(name))


def _num(x, nd=None):
    """Số hợp lệ cho JSON (NaN/vô cực -> None)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return round(x, nd) if nd is not None else x


def item_sizes() -> dict:
    """Tên size thật của từng mẫu, đọc từ cache data/raw_sku.parquet (có sau lần chạy train). Không có thì trả {}."""
    global _sizes
    if _sizes is None:
        _sizes = {}
        p = C.DATA / "raw_sku.parquet"
        if p.exists():
            try:
                s = pd.read_parquet(p)
                s["item"] = s["item"].astype(str)
                s["size_name"] = s["size_name"].astype(str).str.strip()
                s = s[~s.size_name.str.lower().isin(["", "none", "nan", "(blank)"])].drop_duplicates(["item", "size_name"])
                s["_age"] = s.size_name.map(F.size_to_age).fillna(99.0)
                s = s.sort_values(["item", "_age", "size_name"])
                _sizes = s.groupby("item").size_name.apply(list).to_dict()
            except Exception:
                _sizes = {}
    return _sizes


def _fit(imin, imax, age) -> str:
    """ok = size hợp tuổi bé; off = lệch; unknown = thiếu thông tin (không loại)."""
    if age is None or pd.isna(imin) or pd.isna(imax):
        return "unknown"
    return "ok" if bool(np.all(F.size_compatible(imin, imax, age))) else "off"


def _reasons(r: Recommender, row: int, idx) -> dict:
    """Tín hiệu mạnh nhất của từng mẫu, đọc từ chính các đặc trưng của mô hình xếp hạng (chỉ có khi mô hình là LGBMRanker).
    Đây là mô tả đặc trưng, không phải bằng chứng nhân quả."""
    m = r.model
    if not hasattr(m, "l1"):
        return {}
    try:
        from src.models import build_rank_frame
        X, _, _, i = build_rank_frame(r.ctx, m.l1, np.array([row]), m.topn)
    except Exception:
        return {}
    pos = {int(j): n for n, j in enumerate(i)}
    out = {}
    for j in idx:
        n = pos.get(int(j))
        if n is None:
            continue
        x = X.iloc[n]
        tags = []
        if x["knn_rank"] < 30:
            tags.append("Giống các mẫu khách đã mua")
        if x["als_rank"] < 30:
            tags.append("Khách có gu tương tự cũng mua")
        if x["group_aff"] >= 0.25:
            tags.append("Ngành hàng khách hay mua")
        if x["seg_rank"] < 30:
            tags.append("Bán chạy với nhóm giới tính/mùa của khách")
        if x["pop_rank"] < 30:
            tags.append("Đang bán chạy toàn chuỗi")
        if x["trend"] > 1.5:
            tags.append("Nhu cầu đang tăng")
        out[int(j)] = tags[:3]
    return out


# --------------------------------------------------------------------------- trang web
@app.get("/", include_in_schema=False)
def index():
    p = WEB / "index.html"
    if not p.exists():
        raise HTTPException(404, "Thiếu web/index.html")
    return FileResponse(p)


# --------------------------------------------------------------------------- API gốc
@app.get("/health")
def health():
    r = get_rec()
    return {"status": "ok", "model": r.name, "trained_until": r.trained_until, "n_customers": len(r.ctx.users), "n_items": r.ctx.n_items}


@app.get("/recommend")
def recommend(customer_id: str = Query(..., min_length=1), k: int = Query(C.K, ge=1, le=50), size_filter: bool = True):
    """Top-k sản phẩm gợi ý. Khách chưa có lịch sử nhận top bán chạy (source = fallback_popularity)."""
    r = get_rec()
    df = r.recommend(customer_id, k, size_filter)
    return {"customer_id": customer_id, "known_customer": r.known(customer_id), "k": k,
            "items": df[["rank", "item", "product_name", "group_cat", "score", "source"]].to_dict("records")}


# --------------------------------------------------------------------------- API cho trang demo
@app.get("/demo/samples")
def demo_samples():
    """Khách mẫu để bấm thử (chọn cố định theo seed, chỉ gồm khách có lịch sử đủ để xem được gợi ý)."""
    r = get_rec()
    um = r.ctx.user_meta
    rng = np.random.default_rng(C.SEED)
    ok = um.age_est.notna()

    def pick(mask):
        ids = um.index[mask]
        return None if len(ids) == 0 else str(rng.choice(ids))

    out = []
    for mask, name in ((ok & (um.seg == 0) & (um.n_inv >= 3), "Bé gái"), (ok & (um.seg == 1) & (um.n_inv >= 3), "Bé trai"),
                       (ok & (um.n_inv == 1), "Mua 1 lần")):
        cid = pick(mask)
        if cid is not None:
            a = float(um.loc[cid, "age_est"])
            out.append({"customer_id": cid, "label": f"Khách thành viên {len(out) + 1} ({name}, ~{a:.0f} tuổi)"})
    out.append({"customer_id": COLD_ID, "label": "Khách mới (cold-start)"})
    allu = um.index.to_numpy()
    chosen = set(map(str, rng.choice(allu, size=min(300, len(allu)), replace=False))) | {o["customer_id"] for o in out if o["customer_id"] != COLD_ID}
    return {"samples": out, "customers": sorted(chosen)}


@app.get("/demo/recommend")
def demo_recommend(customer_id: str = Query(..., min_length=1), k: int = Query(C.K, ge=1, le=30), size_filter: bool = True):
    r = get_rec()
    ctx = r.ctx
    cid = customer_id.strip()
    t0 = time.perf_counter()
    df = r.recommend(cid, k, size_filter)
    latency = (time.perf_counter() - t0) * 1000
    df = df[df.score > -1e8]                                     # bỏ mẫu không còn ứng viên hợp lệ
    known = r.known(cid)

    row, age, gender, basis = None, None, None, None
    if known:
        row = ctx.user_idx[cid]
        u = ctx.user_meta.iloc[row]
        age = _num(u.age_est)
        gender = {0: "Bé gái", 1: "Bé trai"}.get(int(u.seg), "Chưa rõ giới tính")
        seen = ctx.seen[row].indices
        fav = [g for g, _ in Counter(str(ctx.groups[j]) for j in seen).most_common(2)]
        a = ctx.agg[ctx.agg.customer_id == cid].sort_values("last", ascending=False).head(8)
        basis = {"n_items": int(u.n_items), "n_invoices": int(u.n_inv), "days_since_last": _num(u.days_since_last),
                 "on_sale_count": int(len(seen)), "favorite_groups": fav,
                 "recent_items": [{"item": str(x)} for x in a["item"]]}

    idx = [ctx.item_idx[x] for x in df["item"]]
    why = _reasons(r, row, idx) if known else {}
    sizes = item_sizes()
    items = []
    for (_, x), j in zip(df.iterrows(), idx):
        m = ctx.item_meta.iloc[j]
        tags = why.get(j) or (["Đang bán chạy toàn chuỗi"] if not known else [])
        items.append({
            "rank": int(x["rank"]), "item": str(x["item"]), "name": str(x["product_name"] or ""), "group": str(x["group_cat"]),
            "price": _num(m.get("price")), "score": _num(x["score"], 4), "source": str(x["source"]),
            "sizes": sizes.get(str(x["item"]), [])[:12], "age_range": [_num(m.age_min, 1), _num(m.age_max, 1)],
            "fit": _fit(m.age_min, m.age_max, age), "reasons": tags})
    return {"customer_id": cid, "known": known, "k": k, "size_filter": size_filter, "latency_ms": round(latency, 1),
            "segment": {"personalized": known, "label": "Thành viên (cá nhân hóa)" if known else "Khách mới (cold-start)"},
            "model": {"name": r.name if known else "PopGlobal", "label": label(r.name) if known else "Bán chạy toàn chuỗi (dự phòng)",
                      "trained_until": r.trained_until},
            "child": {"age": age, "gender": gender}, "basis": basis, "items": items}
