"""Kiểm thử preprocessing end-to-end trên dữ liệu giả (fixture ``prepped`` trong conftest). Chạy: pytest -q"""
from pathlib import Path

from src.data import get_split, load_manifest, read_mask

def test_manifest_and_files(prepped):
    cfg, res = prepped
    df = load_manifest(cfg.output_dir)
    assert len(df) > 300
    assert Path(df.image_path[0]).exists() and Path(df.mask_path[0]).exists()
    for scheme in ("mixed", "external"):
        tr = get_split(df, scheme, "train")
        assert set(tr[f"cv_fold_{scheme}"]) == set(range(cfg.n_cv_folds))
    ext = get_split(df, "external", "external")
    assert set(ext.dataset) == {"BananaImageBD"}
    assert "BananaImageBD" not in set(get_split(df, "external", "train").dataset)


def test_fruit_views_same_split(prepped):
    """4 góc của cùng 1 quả BananaID phải cùng nhóm và cùng split; dataset khác không có fruit_id."""
    cfg, res = prepped
    df = load_manifest(cfg.output_dir)
    bid = df[df.dataset == "BananaID"]
    assert bid.fruit_id.notna().all()
    assert df[df.dataset != "BananaID"].fruit_id.isna().all()
    assert (bid.groupby("fruit_id").size() > 1).any()
    assert (bid.groupby("fruit_id")["group"].nunique() == 1).all()
    for scheme in ("mixed", "external"):
        assert (bid.groupby("fruit_id")[f"split_{scheme}"].nunique() == 1).all()


def test_fruit_ids_parse():
    import pandas as pd

    from src.preprocessing.dedup import fruit_ids
    df = pd.DataFrame({"dataset": ["BananaID"] * 4 + ["BananaImageBD"],
                       "src_path": ["a/Saba_Overripe_Bottom_0010.jpg", "a/Saba_Overripe_RIght_10.jpg",
                                    "a/Mas_Half_Ripe_left_0007.jpg", "a/khac.jpg", "b/Green_172.jpg"]})
    f = fruit_ids(df)
    assert f[0] == f[1] == "BananaID|saba|overripe|10"
    assert f[2] == "BananaID|mas|half_ripe|7"
    assert f[3:].isna().all()


def test_masks_reasonable(prepped):
    cfg, res = prepped
    df = load_manifest(cfg.output_dir)
    assert df.mask_fallback.mean() < 0.1
    m = read_mask(df.mask_path[0])
    assert m.shape == (cfg.image_size, cfg.image_size)
    assert 0.02 < m.mean() < 0.6
