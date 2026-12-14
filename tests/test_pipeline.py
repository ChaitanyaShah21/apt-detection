import numpy as np
import pandas as pd
import pytest

from data_loader import load_dapt2020
from metrics import binary_metrics, multiclass_metrics
from models import HybridRFXGB, SubsampledFit, random_forest, xgboost
from preprocessing import clean, correlation_filter, make_splits


# --- data loading ---------------------------------------------------------------------------

def test_headerless_file_keeps_every_row(raw_dir):
    df = load_dapt2020(raw_dir)
    assert len(df) == 40 + 50 + 25
    assert (df["source_file"] == "enp0s3-pvt-thursday.pcap_Flow.csv").sum() == 25
    assert not df["Flow ID"].astype(str).str.startswith("Flow ID").any()


def test_labels_are_normalised(raw_dir):
    df = load_dapt2020(raw_dir)
    assert set(df["Stage"]) == {"Benign", "Reconnaissance", "Lateral Movement"}
    assert set(df.loc[df["Stage"] == "Benign", "Activity"]) == {"Benign"}
    assert df["Label"].tolist() == (df["Stage"] != "Benign").astype(int).tolist()


def test_unknown_stage_is_rejected(raw_dir):
    f = raw_dir / "enp0s3-monday.pcap_Flow.csv"
    df = pd.read_csv(f)
    df.loc[0, "Stage"] = "Exploitation"
    df.to_csv(f, index=False)
    with pytest.raises(ValueError, match="Unexpected Stage"):
        load_dapt2020(raw_dir)


def test_missing_data_dir_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_dapt2020(tmp_path)


# --- cleaning and feature selection ---------------------------------------------------------

def test_clean_drops_identifiers_constants_and_duplicates(raw_dir):
    df = load_dapt2020(raw_dir)
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)           # 5 exact duplicate flows
    df.loc[10, "Flow Duration"] = np.inf                            # one unusable row
    X, labels = clean(df)
    for col in ["Flow ID", "Src IP", "Dst IP", "Src Port", "Timestamp", "Constant Col", "Stage", "Label"]:
        assert col not in X.columns
    assert {"Protocol_6", "Protocol_17"} <= set(X.columns)
    assert not pd.concat([X, labels["Stage"]], axis=1).duplicated().any()
    assert np.isfinite(X.to_numpy()).all()
    assert len(X) == len(labels)


def test_correlation_filter_keeps_first_of_a_correlated_pair():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "b": 2 * a + rng.normal(0, 0.01, 500), "c": rng.normal(size=500)})
    assert correlation_filter(X, 0.9) == ["a", "c"]


# --- the two protocols ----------------------------------------------------------------------

def test_leakage_free_test_set_is_untouched_real_data(binary_data):
    X, y = binary_data
    s = make_splits(X, y, ["Benign", "APT"], "leakage_free", top_k=4)
    assert len(s.y_test) == round(0.3 * len(y))
    assert np.mean(s.y_test) == pytest.approx(np.mean(y), abs=0.01)    # real class ratio
    assert s.counts["train"][0] == pytest.approx(s.counts["train"][1], rel=0.05)  # balanced train
    assert s.X_train.shape[1] == s.X_test.shape[1] == 4


def test_paper_protocol_balances_before_splitting(binary_data):
    X, y = binary_data
    s = make_splits(X, y, ["Benign", "APT"], "paper", top_k=4)
    assert np.mean(s.y_test) == pytest.approx(0.5, abs=0.02)            # artificial 50/50 test set
    assert len(s.y_test) > round(0.3 * len(y))                          # synthetic rows were added


def test_splits_are_reproducible(binary_data):
    X, y = binary_data
    a = make_splits(X, y, ["Benign", "APT"], "leakage_free", seed=7, top_k=4)
    b = make_splits(X, y, ["Benign", "APT"], "leakage_free", seed=7, top_k=4)
    assert a.features == b.features
    np.testing.assert_array_equal(a.X_test, b.X_test)


# --- the hybrid -----------------------------------------------------------------------------

def test_combo_vote_is_an_or_of_rf_and_xgb(binary_data):
    X, y = binary_data
    X = X.to_numpy()
    hyb = HybridRFXGB("combo", seed=0).fit(X, y)
    rf, xgb = random_forest(0).fit(X, y), xgboost(0).fit(X, y)
    np.testing.assert_array_equal(hyb.predict(X), rf.predict(X) | xgb.predict(X))
    np.testing.assert_allclose(hyb.predict_proba(X), (rf.predict_proba(X) + xgb.predict_proba(X)) / 2)


def test_soft_vote_takes_argmax_of_averaged_probabilities(binary_data):
    X, y = binary_data
    X = X.to_numpy()
    hyb = HybridRFXGB("soft", seed=0).fit(X, y)
    np.testing.assert_array_equal(hyb.predict(X), hyb.predict_proba(X).argmax(axis=1))


def test_combo_vote_refuses_multiclass():
    X = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(ValueError, match="binary"):
        HybridRFXGB("combo").fit(X, np.arange(30) % 3)


def test_subsampled_fit_is_stratified_and_capped():
    from sklearn.dummy import DummyClassifier
    y = np.r_[np.zeros(900, int), np.ones(100, int)]
    X = np.arange(len(y)).reshape(-1, 1).astype(float)
    m = SubsampledFit(DummyClassifier(), max_train=200, seed=0).fit(X, y)
    assert m.estimator_.n_features_in_ == 1
    assert list(m.classes_) == [0, 1]
    assert m.estimator_.class_prior_ == pytest.approx([0.9, 0.1])


# --- metrics --------------------------------------------------------------------------------

def test_binary_metrics_against_hand_counts():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    m = binary_metrics(y_true, y_pred, y_pred.astype(float))
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (3, 1, 2, 4)
    assert m["Precision"] == pytest.approx(4 / 5)
    assert m["Recall"] == pytest.approx(4 / 6)
    assert m["FPR"] == pytest.approx(1 / 4)
    assert m["TNR"] + m["FPR"] == pytest.approx(1)
    assert m["FNR"] + m["Recall"] == pytest.approx(1)


def test_multiclass_alarm_view():
    names = ["Benign", "Recon", "Lateral"]
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 0, 0, 2, 1, 0, 2])  # one false alarm, one missed APT flow
    proba = np.eye(3)[y_pred]
    m = multiclass_metrics(y_true, y_pred, proba, names)
    assert m["FPR"] == pytest.approx(1 / 4)
    assert m["APT detection rate"] == pytest.approx(3 / 4)   # stage confusion still counts as detected
    assert m["Recall: Recon"] == pytest.approx(0.5)
