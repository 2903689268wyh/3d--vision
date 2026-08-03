import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))

from ultralytics.models.sam import SAM3SemanticPredictor  # noqa: E402


IMAGE_PATH = Path(r"C:\Users\lenovo\AppData\Local\Temp\codex-clipboard-8d7dbd7e-6c43-478b-8e15-e8be3164c066.jpg")
MODEL_PATH = Path(r"D:\SAM3\sam3.pt")
OUT_DIR = Path("sam3_outputs")
PROMPT = "black PCB enclosure"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    image = cv2.imread(str(IMAGE_PATH))
    predictor = SAM3SemanticPredictor(
        overrides={
            "model": str(MODEL_PATH),
            "task": "segment",
            "mode": "predict",
            "conf": 0.10,
            "save": False,
            "verbose": False,
        }
    )
    predictor.set_image(str(IMAGE_PATH))
    results = predictor(text=[PROMPT])
    result = results[0] if isinstance(results, list) else results
    masks = result.masks.data.detach().cpu().numpy().astype(bool)
    scores = result.boxes.conf.detach().cpu().numpy().astype(float)

    h, w = image.shape[:2]
    image_area = h * w
    selected = []
    for i, mask in enumerate(masks):
        area = int(mask.sum())
        # Keep the two confident object-sized masks; reject the huge blue tray mask and tiny fragments.
        if scores[i] >= 0.50 and 20_000 <= area <= image_area * 0.08:
            selected.append(i)

    union = np.zeros((h, w), dtype=bool)
    for i in selected:
        union |= masks[i]

    overlay = image.copy()
    overlay[union] = (overlay[union] * 0.35 + np.array([0, 255, 80]) * 0.65).astype(np.uint8)
    contours, _ = cv2.findContours(union.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 3)
    cv2.putText(
        overlay,
        f"{PROMPT} | kept masks: {selected}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 0, 255),
        2,
    )

    cv2.imwrite(str(OUT_DIR / "final_black_enclosures_overlay.jpg"), overlay)
    cv2.imwrite(str(OUT_DIR / "final_black_enclosures_mask.png"), union.astype(np.uint8) * 255)
    print(f"prompt={PROMPT}")
    print(f"selected={selected}")
    print(f"scores={[round(float(scores[i]), 3) for i in selected]}")
    print(f"areas={[int(masks[i].sum()) for i in selected]}")
    print(f"overlay={(OUT_DIR / 'final_black_enclosures_overlay.jpg').resolve()}")
    print(f"mask={(OUT_DIR / 'final_black_enclosures_mask.png').resolve()}")


if __name__ == "__main__":
    main()
