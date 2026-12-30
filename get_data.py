#!/usr/bin/env python3
"""Fetch the small graphs from their public sources, or build dataset.zip.

    python get_data.py                      # download, check, and place under data/
    python get_data.py --from-dir DIR       # use files already downloaded to DIR
    python get_data.py --zip                # afterwards also write dataset.zip

Photo, Computers and CS are the files of shchur/gnn-benchmark (MIT licence), unchanged.
Yelp and Amazon come from YingtongDou/CARE-GNN (Apache-2.0): the union of the three
relations, made undirected, without self-loops. Every download is pinned to a commit and
checked against its SHA-256. T-Finance is not included. ogbn-* are fetched by ogb.
"""
import argparse
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
SHCHUR = "https://raw.githubusercontent.com/shchur/gnn-benchmark/99356931fd6158a05de41632669d5ab69e6e105e/data/npz/"
CARE = "https://raw.githubusercontent.com/YingtongDou/CARE-GNN/a64ff7523e187a24251f7ca88435d2c9d8f7dcd9/data/"
SOURCES = {
    "photo": (SHCHUR + "amazon_electronics_photo.npz", "bdb1feb8e6ff42ee44024b04479145029c563fd42fc31bff80af20887ba0439a"),
    "computers": (SHCHUR + "amazon_electronics_computers.npz", "736ba1d9fd85eac2da83a5ad25c463f04b0031a6ca01563f90a7099d9e8ffb2c"),
    "cs": (SHCHUR + "ms_academic_cs.npz", "933c745734e78908c7eb77172a673fee0503f30e26e5a99b36814d88534c42e3"),
    "yelp": (CARE + "YelpChi.zip", "3a31296b951e6c8158dddb783ff2c62709fa987d106bbe21e59f8e119053cec3"),
    "amazon": (CARE + "Amazon.zip", "c1b7a1f8cd8621467d5121b690fef61a7d398e4f582232bb3e8a154424f7a5b9"),
}
MAT = {"yelp": "YelpChi.mat", "amazon": "Amazon.mat"}
RELATIONS = {"yelp": ("net_rur", "net_rtr", "net_rsr"), "amazon": ("net_upu", "net_usu", "net_uvu")}


def target(name):
    return f"data/{name}/{name}.{'zip' if name in MAT else 'npz'}"


def fetch(name, folder):
    url, sha = SOURCES[name]
    if folder:
        raw = open(os.path.join(folder, url.rsplit("/", 1)[1]), "rb").read()
    else:
        print(f"  downloading {url}", flush=True)
        raw = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{name}: checksum differs from the one recorded here; not used")
    return raw


def fraud_graph(raw, name):
    """The .mat file as the PyG graph the study uses."""
    import numpy as np
    import scipy.io
    import torch
    from torch_geometric.data import Data
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        inside = [n for n in z.namelist() if os.path.basename(n) == MAT[name]]
        m = scipy.io.loadmat(io.BytesIO(z.read(inside[0])))
    A = sum(m[r].tocsr().astype(bool).astype(np.int8) for r in RELATIONS[name])
    A = (A + A.T).tocoo()
    ok = (A.row != A.col) & (A.data != 0)
    ei = np.stack([A.row[ok], A.col[ok]]).astype(np.int64)
    ei = ei[:, np.lexsort((ei[1], ei[0]))]
    x = m["features"]
    x = np.asarray(x.todense() if hasattr(x, "todense") else x).astype(np.float32)
    y = np.asarray(m["label"]).ravel().astype(np.int64)
    return Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei), y=torch.from_numpy(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    ap.add_argument("--from-dir", help="folder that already holds the downloads, under their public names")
    ap.add_argument("--zip", action="store_true", help="also pack data/ into dataset.zip")
    a = ap.parse_args()
    os.chdir(ROOT)
    for name in a.datasets:
        path = target(name)
        if os.path.exists(path):
            print(f"  {path} exists, left as it is")
            continue
        raw = fetch(name, a.from_dir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        if name in MAT:
            import torch
            torch.save(fraud_graph(raw, name), tmp)
        else:
            open(tmp, "wb").write(raw)
        os.replace(tmp, path)
        print(f"  wrote {path}")
    if a.zip:
        if os.path.exists("dataset.zip"):
            sys.exit("dataset.zip exists; move it away first")
        with zipfile.ZipFile("dataset.zip.part", "w", zipfile.ZIP_DEFLATED) as z:
            for name in a.datasets:
                z.write(target(name), target(name))
        os.replace("dataset.zip.part", "dataset.zip")
        print(f"  wrote dataset.zip, {os.path.getsize('dataset.zip') / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
