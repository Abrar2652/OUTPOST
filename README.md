# OUTPOST: Open-Set Graph Anomaly Detection

OUTPOST detects graph anomalies from classes that were never labeled during training.

## Install

```bash
conda create -n outpost python=3.11 -y && conda activate outpost
pip install -r requirements.txt
```

## Data

Photo, Computers, CS, Yelp and Amazon are in `dataset.zip` (43 MB), attached to the GitHub release. Put it in the repository root and `reproduce.py` unpacks it. Alternatively, `python get_data.py` rebuilds the same graphs from their public sources and checks each download. Photo, Computers and CS come from shchur/gnn-benchmark (MIT), and Yelp and Amazon from YingtongDou/CARE-GNN (Apache-2.0). In Amazon, nodes 0 to 3304 are unlabeled in the source but stored as normal, as in the paper's experiments. T-Finance is not included.

## Run

Ensure `dataset.zip` is placed in the repository root if you are running Photo, Computers, CS, or Yelp. (ogbn datasets will download automatically).

```bash
python reproduce.py --quick           # 3-epoch end-to-end check
python reproduce.py --seeds 42 0 1    # Photo, Computers, CS, Yelp, ogbn-arxiv, ogbn-mag
```

Runs can be interrupted; `--resume` continues.
