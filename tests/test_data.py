import io
import os
import stat
import zipfile

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from PIL import Image

from datagenesis.config import CorruptionConfig
from datagenesis.data.assets import AssetStore
from datagenesis.data.corrupt import corrupt, truth_path
from datagenesis.data.export import export
from datagenesis.data.ingest import assign_splits, ingest
from datagenesis.data.profile import profile
from datagenesis.data.sources import Record, Source, extract_zip, folder
from datagenesis.data.versions import VersionStore
from datagenesis.errors import IntegrityError, LeakageError, NotFoundError, ValidationError
from datagenesis.intelligence.neighbors import duplicate_groups


def test_ingest_covers_all_splits(store, root):
    assert sum(root.counts.values()) + root.info["issues"].get("cross_split_duplicate", 0) == 1797
    m = store.manifest(root.id)
    for split in ("train", "probe", "val", "test"):
        assert m.filter(pl.col("split") == split)["label"].n_unique() == 10


def test_ingest_is_reproducible(tmp_path, root):
    from datagenesis.data.sources import digits
    assert ingest(VersionStore(tmp_path), digits()).id == root.id


def test_assets_round_trip_across_shards(tmp_path, rng):
    x = rng.integers(0, 256, (25, 6, 5, 3), np.uint8)
    a = AssetStore(tmp_path)
    asset, hashes = a.write(iter(x), shard_rows=10)
    assert len(list((tmp_path / asset).glob("shard-*.npy"))) == 3 and len(hashes) == 25
    pick = np.array([24, 0, 13, 13, 9])
    assert (a.read(np.array([asset] * 5), pick) == x[pick]).all()


def test_assets_detect_corruption(tmp_path, rng):
    a = AssetStore(tmp_path)
    asset, _ = a.write(iter(rng.integers(0, 256, (5, 4, 4, 1), np.uint8)))
    a.verify(asset)
    p = tmp_path / asset / "shard-00000.npy"
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 1
    p.write_bytes(raw)
    with pytest.raises(IntegrityError):
        a.verify(asset)


def test_folder_import_records_bad_files(tmp_path, rng):
    data = tmp_path / "pets"
    for c in ("cat", "dog"):
        (data / c).mkdir(parents=True)
        for i in range(20):
            Image.fromarray(rng.integers(0, 256, (20, 30, 3), np.uint8)).save(data / c / f"{i}.png")
    (data / "cat" / "broken.png").write_bytes(b"not an image")
    (data / "cat" / "notes.txt").write_text("hello")
    Image.new("RGB", (20, 20), "white").save(data / "dog" / "blank.png")
    # The same picture under both labels
    same = Image.fromarray(rng.integers(0, 256, (20, 20, 3), np.uint8))
    same.save(data / "cat" / "same.png")
    same.save(data / "dog" / "same.png")
    s = VersionStore(tmp_path / "home")
    v = ingest(s, folder(data, "pets"))
    assert v.classes == ["cat", "dog"] and v.shape == [32, 32, 3]
    assert v.info["issues"] == {"corrupted": 1, "unsupported": 1, "blank": 1, "label_conflict": 2}
    assert sum(v.counts.values()) == 42


def test_folder_import_keeps_official_splits_and_removes_overlap(tmp_path, rng):
    data = tmp_path / "d"
    images = rng.integers(0, 256, (44, 32, 32, 3), np.uint8)
    n = 0
    for split, count in (("train", 16), ("test", 6)):
        for c in ("a", "b"):
            (data / split / c).mkdir(parents=True)
            for i in range(count):
                Image.fromarray(images[n]).save(data / split / c / f"{i}.png")
                n += 1
    Image.fromarray(images[32]).save(data / "train" / "a" / "leak.png")     # images[32] is a test image
    s = VersionStore(tmp_path / "home")
    v = ingest(s, folder(data, "d"))
    assert v.counts["test"] == 12 and v.info["issues"] == {"cross_split_duplicate": 1}


def test_empty_or_single_class_folder_is_rejected(tmp_path):
    (tmp_path / "x" / "only").mkdir(parents=True)
    with pytest.raises(ValidationError):
        folder(tmp_path / "x", "x")


def test_zip_traversal_is_refused(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    (tmp_path / "a.zip").write_bytes(buf.getvalue())
    (tmp_path / "out").mkdir()
    with pytest.raises(ValidationError):
        extract_zip(tmp_path / "a.zip", tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_bad_labels_are_dropped(tmp_path, rng):
    x = rng.integers(0, 256, (41, 8, 8, 1), np.uint8)
    recs = (Record(x[i], 9 if i == 40 else i % 2, "", str(i)) for i in range(41))
    v = ingest(VersionStore(tmp_path), Source("s", ["a", "b"], recs))
    assert v.info["issues"] == {"bad_label": 1}


@hsettings(max_examples=30, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 30)), min_size=1, max_size=120), st.integers(0, 5))
def test_identical_images_never_cross_splits(rows, seed):
    f = pl.DataFrame({"sha": [f"h{h}" for _, h in rows], "label": [c for c, _ in rows], "split": [""] * len(rows)})
    out = assign_splits(f, seed, 0.2, 0.2, 0.1)
    assert out.height == f.height
    assert out.group_by("sha").agg(pl.col("split").n_unique().alias("n"))["n"].max() == 1


def test_duplicate_groups(rng):
    e = rng.normal(size=(50, 16))
    e[10] = e[3] * 2            # cosine similarity ignores scale
    e[20] = e[3] + 1e-5
    g = duplicate_groups(e, 0.999)
    assert g[3] == g[10] == g[20] and len(np.unique(g)) == 48


def test_corruption_matches_ground_truth(store, root, damaged):
    t = pl.read_parquet(truth_path(store, damaged.id))
    train = store.split(damaged.id, "train").join(t, on="sample_id")
    assert train.height == 600
    assert t["noisy"].sum() == 90 and t["duplicate"].sum() == 60
    assert ((train["label"] != train["true_label"]) == train["noisy"]).all()
    assert store.split(damaged.id, "test").equals(store.split(root.id, "test"))
    originals = dict(store.split(root.id, "train").select("sha", "label").iter_rows())
    assert all(originals[s] == y for s, y in train.select("sha", "true_label").iter_rows())
    counts = train.filter(~pl.col("duplicate"))["true_label"].value_counts()["count"]
    assert 2.5 < counts.max() / counts.min() < 3.5


def test_corruption_rejects_impossible_profile(store, root):
    with pytest.raises(ValidationError):
        corrupt(store, root, CorruptionConfig(pool_size=1200, imbalance_ratio=50))


# -- versions ----------------------------------------------------------------------------------------------------
def test_versions_are_immutable_and_content_addressed(store, root):
    rows = store.split(root.id, "train")[:50]
    a = store.create_child(root, rows, "test")
    assert store.create_child(root, rows.sample(fraction=1, shuffle=True, seed=1), "test").id == a.id
    path = store.dir / a.id / "manifest.parquet"
    with pytest.raises(PermissionError):
        path.write_bytes(b"x")
    store.verify(a.id)


def test_tampered_manifest_is_detected(store, root):
    v = store.create_child(root, store.split(root.id, "train")[50:90], "test")
    path = store.dir / v.id / "manifest.parquet"
    os.chmod(path, stat.S_IWRITE)
    store.split(root.id, "train")[:10].write_parquet(path)
    with pytest.raises(IntegrityError):
        store.verify(v.id)


def test_lineage_and_compare(store, root):
    t = store.split(root.id, "train")
    a = store.create_child(root, t[:30], "a")
    b = store.create_child(a, t[10:50], "b")
    assert [v.id for v in store.lineage(b.id)] == [b.id, a.id, root.id]
    c = store.compare(a.id, b.id)
    assert (c["added"], c["removed"], c["kept"]) == (20, 10, 20)
    with pytest.raises(NotFoundError):
        store.get("../../etc")


@pytest.mark.parametrize("split", ["probe", "val", "test"])
def test_held_out_samples_cannot_enter_training(store, root, split):
    train = store.split(root.id, "train")[:20]
    held = store.split(root.id, split)[:1]
    with pytest.raises(LeakageError):                                    # as itself
        store.create_child(root, pl.concat([train, held]), "x")
    renamed = held.with_columns(pl.lit("train").alias("split"), pl.lit("new-id").alias("sample_id"))
    with pytest.raises(LeakageError):                                    # same pixels, new name
        store.create_child(root, pl.concat([train, renamed]), "x")
    derived = renamed.with_columns(pl.lit("synthetic").alias("origin"), pl.lit("fresh").alias("sha"),
                                   pl.lit(held["sample_id"][0]).alias("parent_id"))
    with pytest.raises(LeakageError):                                    # derived from it
        store.create_child(root, pl.concat([train, derived]), "x")


def test_profile(store, root):
    p = profile(store, root.id)
    assert sum(p["distribution"]["train"]) == root.counts["train"]
    assert 0.99 < p["class_balance"] <= 1 and p["imbalance_ratio"] >= 1


@pytest.mark.parametrize("fmt", ["parquet", "webdataset"])
def test_export_round_trip(store, root, tmp_path, fmt):
    pytest.importorskip("webdataset")
    v = store.create_child(root, store.split(root.id, "train")[:20], "export")
    files = export(store, v.id, tmp_path, fmt, shard_rows=8)
    assert len([f for f in files if f.name.startswith("train")]) == 3
    if fmt == "parquet":
        rows = pl.concat([pl.read_parquet(f) for f in files if f.name.startswith("train")]).sort("sample_id")
        src = store.split(v.id, "train")
        assert rows["label"].to_list() == src["label"].to_list()
        assert (np.asarray(Image.open(io.BytesIO(rows["image"][0]))) == store.images(src[:1])[0, ..., 0]).all()
