from ml.eval.metrics import compute_metrics, _accuracy, _macro_f1, _mae, _expected_calibration_error

def test_compute_metrics():
    y_true = [0, 1, 2, 1]
    y_pred = [0, 1, 1, 1]
    y_true_reg = [0.1, 0.5, 0.9, 0.5]
    y_pred_reg = [0.1, 0.4, 0.9, 0.6]
    y_pred_proba = [
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.1, 0.6, 0.3],
        [0.2, 0.6, 0.2],
    ]

    metrics = compute_metrics(
        y_true_class=y_true,
        y_pred_class=y_pred,
        y_true_reg=y_true_reg,
        y_pred_reg=y_pred_reg,
        y_pred_proba=y_pred_proba,
        n_classes=3,
        n_bins=10
    )

    assert "accuracy" in metrics
    assert metrics["accuracy"] == 0.75 # 3/4 correct
    assert "macro_f1" in metrics
    assert "mae" in metrics
    assert "ece" in metrics

def test_accuracy_empty():
    assert _accuracy([], []) == 0.0

def test_macro_f1_edge_cases():
    assert _macro_f1([], [], 0) == 0.0
    # True positives = 0, false pos = 0
    assert _macro_f1([0], [1], 2) == 0.0

def test_mae_edge_cases():
    assert _mae(None, None) == 0.0
    assert _mae([], []) == 0.0

def test_ece_edge_cases():
    assert _expected_calibration_error([0], None, 10) == 0.0
    assert _expected_calibration_error([0], [[0.9]], 0) == 0.0
    assert _expected_calibration_error([0], [[]], 10) == 0.0
