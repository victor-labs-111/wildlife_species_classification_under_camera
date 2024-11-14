"""Contact sheet of the errors that get past review on unseen cameras
(wrong but confident enough to be accepted). Used for notes/error_review.md.

    python error_sheet.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from camshift import config as C
from camshift.data import image_path
from camshift.features import load_image


def main(n=12):
    p = pd.read_csv(C.RESULTS / "test_predictions.csv")
    names = pd.read_csv(C.SUBSET_CSV.parent / "species.csv").set_index("label")["name"]
    bad = p[(p.split == "test") & p.accepted & ~p.correct]
    # most confident first, at most 2 per camera so one camera doesn't fill the sheet
    bad = bad.sort_values("conf", ascending=False)
    bad = bad[bad.groupby("camera").cumcount() < 2].head(n)

    fig, axes = plt.subplots(3, 4, figsize=(12, 6.6))
    for ax, (_, r) in zip(axes.flat, bad.iterrows()):
        ax.imshow(load_image(image_path(r.image_id)))
        ax.set_title(f"cam {r.camera}: {names[r.label]}\n-> {names[r.pred]} ({r.conf:.2f})", fontsize=7)
        ax.axis("off")
    for ax in axes.flat[len(bad):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(C.RESULTS / "accepted_errors_unseen.png", dpi=90)
    bad.to_csv(C.RESULTS / "accepted_errors_unseen.csv", index=False, float_format="%.4f")
    print(bad.to_string())


if __name__ == "__main__":
    main()
