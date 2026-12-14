import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402

FEATURES = ["Dst Port", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Pkt Len Max",
            "Flow Byts/s", "Constant Col"]
HEADER = config.ID_COLUMNS[:4] + ["Dst Port", "Protocol", "Timestamp"] + FEATURES[1:] + ["Activity", "Stage"]


def flow_rows(n, stage, activity, rng, start=0):
    rows = []
    for i in range(n):
        attack = stage.lower() != "benign"
        rows.append({
            "Flow ID": f"f{start + i}", "Src IP": "10.0.0.1", "Dst IP": "10.0.0.2",
            "Src Port": 40000 + i, "Dst Port": int(rng.choice([80, 443]) if not attack else rng.choice([22, 3306])),
            "Protocol": int(rng.choice([6, 17])), "Timestamp": "01/01/2020 10:00",
            "Flow Duration": float(rng.normal(5000 if attack else 1000, 100)),
            "Tot Fwd Pkts": float(rng.integers(1, 50)), "Tot Bwd Pkts": float(rng.integers(1, 50)),
            "Fwd Pkt Len Max": float(rng.normal(300 if attack else 900, 30)),
            "Flow Byts/s": float(rng.normal(1e4, 1e3)), "Constant Col": 0.0,
            "Activity": activity, "Stage": stage,
        })
    return pd.DataFrame(rows)[HEADER]


@pytest.fixture
def raw_dir(tmp_path):
    """Three tiny DAPT2020-like CSVs, one of them without a header row (like pvt-thursday)."""
    rng = np.random.default_rng(0)
    flow_rows(40, "BENIGN", "BENIGN", rng).to_csv(tmp_path / "enp0s3-monday.pcap_Flow.csv", index=False)
    pd.concat([flow_rows(30, "Benign", "Normal", rng, 100),
               flow_rows(20, "Reconnaissance", "Network Scan", rng, 200)]
              ).to_csv(tmp_path / "enp0s3-public-tuesday.pcap_Flow.csv", index=False)
    flow_rows(25, "lateral movement", "Backdoor", rng, 300).to_csv(
        tmp_path / "enp0s3-pvt-thursday.pcap_Flow.csv", index=False, header=False)
    return tmp_path


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(1)
    n_benign, n_apt = 600, 150
    X = np.vstack([rng.normal(0, 1, (n_benign, 6)), rng.normal(1.2, 1, (n_apt, 6))])
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    y = np.r_[np.zeros(n_benign, int), np.ones(n_apt, int)]
    return X, y
