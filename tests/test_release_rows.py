"""Reviewer-facing check using only public files: the HDF5 release and the study rows file.
python tests/test_release_rows.py <tcad_bench_v1.1.h5> <study_rows_v1.1.json>
Checks: file hash matches the rows file; paper/<split> lists exactly the evaluated devices;
family and material in the H5 metadata match each row; no evaluated device is a training device."""
import sys, json, hashlib, h5py, numpy as np
h5p, rp = sys.argv[1], sys.argv[2]
d = json.load(open(rp)); rows = d["rows"]
h = hashlib.sha256()
with open(h5p, "rb") as fh:
    for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
assert h.hexdigest() == d["h5_sha256"], "H5 file does not match the rows file"
f = h5py.File(h5p, "r"); meta = json.loads(f["meta"][()])
recs = meta["records"] if isinstance(meta, dict) and "records" in meta else meta
train = set(np.asarray(f["paper/training_pairs"])[:, 0].tolist())
for s, rr in rows.items():
    ids = [r["h5_index"] for r in rr]
    assert sorted(ids) == sorted(np.asarray(f["paper/" + s]).tolist()), s
    for r in rr:
        m = recs[r["h5_index"]]
        assert m["family"] == r["family"] and m["material"] == r["material"], (s, r["h5_index"])
    assert not train.intersection(ids), s
    print(f"{s:12s} {len(ids):5d} devices ok")
print("ALL PASS")
