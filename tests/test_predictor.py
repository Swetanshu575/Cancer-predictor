from predictor import evaluate, load_data, make_model


def test_data_is_clean():
    features, labels = load_data()
    assert features.shape == (569, 30) and not features.isna().any().any()
    assert labels.sum() == 212  # malignant cases in the published dataset


def test_scores_stay_high():
    scores = evaluate(*load_data())
    assert scores["cv_accuracy"] > 0.95 and scores["cv_malignant_recall"] > 0.92


def test_probability_rises_with_worse_measurements():
    features, labels = load_data()
    model = make_model().fit(features, labels)
    benign, malignant = features[labels == 0].mean(), features[labels == 1].mean()
    low, high = (model.predict_proba(row.to_frame().T)[0, 1] for row in (benign, malignant))
    assert low < 0.1 and high > 0.9
