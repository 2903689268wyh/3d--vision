import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))

from ultralytics.models.sam import SAM3SemanticPredictor  # noqa: E402


IMAGE_PATH = Path(r"C:\Users\lenovo\AppData\Local\Temp\codex-clipboard-8d7dbd7e-6c43-478b-8e15-e8be3164c066.jpg")
MODEL_PATH = Path(r"D:\SAM3\sam3.pt")
OUT_DIR = Path("sam3_outputs")

PROMPTS = [
    "black plastic electronic enclosure",
    "black PCB enclosure",
    "black plastic housing",
    "black electronics case",
    "black plastic casing with mounting tabs",
    "black plastic objects inside the blue tray",
]


def to_numpy_masks(result):
    masks = getattr(result, "masks", None)
    if masks is None or masks.data is None:
        return np.zeros((0, result.orig_img.shape[0], result.orig_img.shape[1]), dtype=bool)
    return masks.data.detach().cpu().numpy().astype(bool)


def get_scores(result, n):
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None:
        return [0.0] * n
    return boxes.conf.detach().cpu().numpy().astype(float).tolist()


def overlay_masks(image, masks, scores, prompt):
    overlay = image.copy()
    color = np.array([0, 255, 80], dtype=np.uint8)
    for mask in masks:
        overlay[mask] = (overlay[mask] * 0.45 + color * 0.55).astype(np.uint8)

    contours_img = overlay.copy()
    for idx, mask in enumerate(masks):
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(contours_img, contours, -1, (0, 0, 255), 3)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            label = f"{idx + 1}: {scores[idx]:.2f}" if idx < len(scores) else str(idx + 1)
            cv2.putText(contours_img, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(contours_img, prompt, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return contours_img


def main():
    OUT_DIR.mkdir(exist_ok=True)
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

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

    summary = []
    best = None

    for prompt in PROMPTS:
        results = predictor(text=[prompt])
        result = results[0] if isinstance(results, list) else results
        masks = to_numpy_masks(result)
        scores = get_scores(result, len(masks))
        areas = [int(mask.sum()) for mask in masks]
        summary.append((prompt, len(masks), scores, areas))

        out = overlay_masks(image, masks, scores, prompt)
        safe = "".join(c if c.isalnum() else "_" for c in prompt)[:70]
        cv2.imwrite(str(OUT_DIR / f"{safe}.jpg"), out)

        if masks.size:
            ranked = sorted(range(len(masks)), key=lambda i: (scores[i] if i < len(scores) else 0.0, areas[i]), reverse=True)
            chosen = ranked[0]
            candidate = (scores[chosen] if chosen < len(scores) else 0.0, areas[chosen], prompt, masks[chosen])
            if best is None or candidate[:2] > best[:2]:
                best = candidate

    if best is not None:
        _, _, prompt, mask = best
        best_overlay = overlay_masks(image, np.expand_dims(mask, 0), [best[0]], f"BEST: {prompt}")
        cv2.imwrite(str(OUT_DIR / "best_mask_overlay.jpg"), best_overlay)
        cv2.imwrite(str(OUT_DIR / "best_mask.png"), mask.astype(np.uint8) * 255)

    for prompt, count, scores, areas in summary:
        print(f"{prompt}: masks={count}, scores={[round(s, 3) for s in scores]}, areas={areas}")
    print(f"outputs={OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
