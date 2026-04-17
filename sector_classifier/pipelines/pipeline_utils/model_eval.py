from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import MultiLabelBinarizer


def evaluate(
    y_true: list[list[str]],
    y_pred: list[list[str]],
    valid_sectors: list[str],
) -> dict:
    """Compute, print, and return evaluation metrics.

    Returns
    -------
    dict with:
        ``macro_f1``             – scalar float
        ``classification_report`` – per-class precision / recall / f1 / support
    """
    mlb = MultiLabelBinarizer(classes=sorted(valid_sectors))
    Y_true = mlb.fit_transform(y_true)
    Y_pred = mlb.transform(y_pred)

    present = Y_true.any(axis=0)
    macro_f1 = float(
        f1_score(
            Y_true[:, present], Y_pred[:, present], average="macro", zero_division=0
        )
    )

    report_dict: dict = classification_report(
        Y_true,
        Y_pred,
        target_names=mlb.classes_,
        zero_division=0,
        output_dict=True,
    )
    report_str: str = classification_report(
        Y_true,
        Y_pred,
        target_names=mlb.classes_,
        zero_division=0,
    )

    print(f"\n{'=' * 60}")
    print(f"Macro F1 score: {macro_f1:.4f}")
    print("=" * 60)
    print("\nClassification Report:")
    print(report_str)

    return {
        "macro_f1": macro_f1,
        "classification_report": report_dict,
    }
