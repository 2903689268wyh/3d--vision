# SAM3 PCB Enclosure Segmentation

This project uses a local SAM3 checkpoint with Ultralytics to segment the black PCB/electronics enclosures inside a blue tray.

## Goal

Given an image containing black plastic PCB enclosure shells, segment only the black shells and filter out common false positives such as the blue storage tray.

## Environment

Tested locally with:

- Python 3.13
- Ultralytics 8.4.115
- PyTorch 2.11.0 CUDA 12.8
- NVIDIA RTX 5060 Laptop GPU
- SAM3 checkpoint at `D:\SAM3\sam3.pt`

Install dependencies:

```bash
pip install -r requirements.txt
```

The SAM3 weights are large and are not included in this repository. Place them locally, for example:

```text
D:\SAM3\sam3.pt
```

## Pipeline

1. Load SAM3 with `SAM3SemanticPredictor`.
2. Set the target image.
3. Run several text prompts to inspect which wording works best.
4. Use the prompt `black PCB enclosure`, which detected the two black shells most reliably in the sample image.
5. Filter predictions by confidence and mask area:
   - keep confident medium-sized object masks
   - reject huge masks such as the blue tray
   - reject tiny fragments
6. Save:
   - overlay visualization
   - binary union mask

## Prompt Notes

The best prompt in this sample was:

```text
black PCB enclosure
```

Other tested prompts:

```text
black plastic electronic enclosure
black plastic housing
black electronics case
black plastic casing with mounting tabs
black plastic objects inside the blue tray
```

SAM3 prompts are not simply "shorter is better". In this case, the prompt should be short but discriminative. A generic prompt such as `box` can confuse the black enclosure with the blue tray, while `black PCB enclosure` captures material/color and intended object type.

## Usage

Run all prompts and write visualizations:

```bash
python run_sam3_segment.py
```

Run the filtered final segmentation:

```bash
python run_sam3_filtered.py
```

Outputs are written to:

```text
sam3_outputs/
```

## Results

Final overlay:

![Final overlay](sam3_outputs/final_black_enclosures_overlay.jpg)

Final binary mask:

![Final mask](sam3_outputs/final_black_enclosures_mask.png)

The final filtered run selected two masks:

```text
prompt=black PCB enclosure
selected=[0, 1]
scores=[0.646, 0.645]
areas=[48737, 37967]
```

## Files

- `run_sam3_segment.py`: tries multiple prompts and saves per-prompt overlays.
- `run_sam3_filtered.py`: uses the best prompt and filters masks to produce final outputs.
- `sam3_outputs/final_black_enclosures_overlay.jpg`: final visualization.
- `sam3_outputs/final_black_enclosures_mask.png`: final binary mask.
