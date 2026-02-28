# Running MonoDETR on a custom image set (COCO JSON + pretrained checkpoint)

This repository is KITTI-centric by default, so you cannot point MonoDETR directly to a plain COCO JSON file without adding a custom dataset loader.

## Why the default setup does not work directly

- Dataloader construction only supports `dataset.type == "KITTI"` and raises `NotImplementedError` otherwise.
- The KITTI dataset class expects KITTI folder structure (`ImageSets`, `training/image_2`, `training/calib`, `training/label_2`) and reads per-image calibration (`calib/*.txt`).
- Inference path decodes 3D detections using camera calibration (`P2`) for each image.

Because MonoDETR is a **monocular 3D detector**, your custom pipeline must provide camera intrinsics/projection for each image.

## Minimal integration plan for COCO-style data

1. Keep your existing COCO JSON for image indexing and 2D metadata.
2. Add a new dataset class (e.g. `lib/datasets/custom/custom_dataset.py`) that:
   - reads `images` entries from COCO JSON,
   - returns `(img, P2, targets, info)` with the same keys/types expected by `Tester.inference`,
   - implements `get_calib(img_id)` and `eval(...)` (can be a no-op if you only need prediction files).
3. Update `lib/helpers/dataloader_helper.py` to branch on `cfg['type'] == 'CUSTOM_COCO'` and instantiate your dataset.
4. Add a separate config copied from `configs/monodetr.yaml`, set:
   - `dataset.type: CUSTOM_COCO`
   - `dataset.root_dir` and custom JSON/image paths
   - `dataset.test_split` for your eval/inference split
5. Put your pretrained checkpoint at `outputs/monodetr/checkpoint_best.pth` **or** set `trainer.save_all: True` and `tester.checkpoint` to a numbered file that exists.

## Practical note about calibration

MonoDETR needs `P2` to produce metric 3D boxes. If your COCO JSON does not include calibration/intrinsics, you have two options:

- **Preferred:** supply real intrinsics per image (or per camera).
- **Fallback for experiments:** use a fixed approximate pinhole matrix for all images (results will be unreliable in depth/size).

## Run inference with pretrained MonoDETR

```bash
python tools/train_val.py --config configs/your_custom_infer.yaml --evaluate_only
```

Outputs are written under:

```text
outputs/monodetr/outputs/data/
```

## Mapping this to your viewer script

Your current script uses Ultralytics YOLO for 2D detection display. To use MonoDETR instead:

- Replace `YOLO(...).predict(...)` with a call into a loaded MonoDETR model (`build_model` + checkpoint load).
- Reuse MonoDETR preprocessing (resize/normalize and affine transform logic matching KITTI dataset pipeline).
- Provide calibration (`P2`) alongside each image before decoding detections.
- Use `extract_dets_from_outputs` + `decode_detections` from `lib/helpers/decode_helper.py` to get final boxes.

Without calibration, MonoDETR’s 3D predictions are not physically meaningful.
