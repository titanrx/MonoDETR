import os
import sys
import cv2
import json
import yaml
import torch
import argparse
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)

from lib.helpers.model_helper import build_model
from lib.helpers.decode_helper import extract_dets_from_outputs, decode_detections
from lib.helpers.save_helper import load_checkpoint
from lib.helpers.dataloader_helper import build_dataloader


def draw_overlay(image_bgr, preds, class_names):
    canvas = image_bgr.copy()
    for p in preds:
        cls_id = int(p[0])
        x1, y1, x2, y2 = map(int, p[2:6])
        score = float(p[-1])
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{name} {score:.2f}"
        cv2.putText(canvas, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return canvas


def write_prediction_txt(path, preds, class_names):
    with open(path, 'w') as f:
        for p in preds:
            cls_id = int(p[0])
            class_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            f.write(f"{class_name} 0.0 0")
            for v in p[1:]:
                f.write(f" {float(v):.2f}")
            f.write("\n")


class NoneLogger:
    def info(self, *args, **kwargs):
        pass


def main():
    parser = argparse.ArgumentParser(description='Run MonoDETR inference on custom COCO-style dataset.')
    parser.add_argument('--config', default='configs/custom_coco_infer.yaml', help='Path to YAML config')
    parser.add_argument('--checkpoint', default=None, help='Override checkpoint path')
    parser.add_argument('--output_dir', default=None, help='Override output directory')
    parser.add_argument('--use_calibration_homography', action='store_true',
                        help='Use calibration JSON homography/GPS points to estimate global P2')
    parser.add_argument('--calibration_json', default=None,
                        help='Path to calibration JSON payload with points/H matrices')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.Loader)

    if args.use_calibration_homography:
        cfg['dataset']['use_calibration_homography'] = True
    if args.calibration_json is not None:
        cfg['dataset']['calibration_json'] = args.calibration_json

    ckpt = args.checkpoint or cfg['inference']['checkpoint_path']
    output_dir = args.output_dir or cfg['inference']['output_dir']

    os.makedirs(output_dir, exist_ok=True)
    txt_dir = os.path.join(output_dir, 'labels')
    vis_dir = os.path.join(output_dir, 'overlays')
    os.makedirs(txt_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    _, test_loader = build_dataloader(cfg['dataset'])
    dataset = test_loader.dataset

    # Persist effective calibration mode/parameters used.
    with open(os.path.join(output_dir, 'calibration_used.json'), 'w') as f:
        json.dump(getattr(dataset, 'calibration_info', {'method': 'unknown'}), f, indent=2)

    model, _ = build_model(cfg['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt}')
    load_checkpoint(model=model, optimizer=None, filename=ckpt, map_location=device, logger=NoneLogger())
    model.eval()

    imgid_to_name = {int(im['id']): im.get('file_name', f"{im['id']}.jpg") for im in dataset.images}

    with torch.no_grad():
        pbar = tqdm(total=len(test_loader), desc='Custom inference')
        for inputs, calibs, targets, info in test_loader:
            inputs = inputs.to(device)
            calibs = calibs.to(device)
            img_sizes = info['img_size'].to(device)

            outputs = model(inputs, calibs, targets, img_sizes, dn_args=0)
            dets = extract_dets_from_outputs(outputs=outputs, K=dataset.max_objs, topk=cfg['tester']['topk'])
            dets = dets.detach().cpu().numpy()

            info_np = {k: v.detach().cpu().numpy() for k, v in info.items()}
            calib_objs = [dataset.get_calib(int(i)) for i in info_np['img_id']]
            preds_batch = decode_detections(
                dets=dets,
                info=info_np,
                calibs=calib_objs,
                cls_mean_size=dataset.cls_mean_size,
                threshold=cfg['inference'].get('score_threshold', cfg['tester'].get('threshold', 0.2)),
            )

            for img_id, preds in preds_batch.items():
                file_name = imgid_to_name[int(img_id)]
                stem = os.path.splitext(os.path.basename(file_name))[0]
                txt_path = os.path.join(txt_dir, f'{stem}.txt')
                write_prediction_txt(txt_path, preds, dataset.class_name)

                image_path = file_name if os.path.isabs(file_name) else os.path.join(dataset.images_dir, file_name)
                image = cv2.imread(image_path)
                if image is None:
                    continue
                vis = draw_overlay(image, preds, dataset.class_name)
                cv2.imwrite(os.path.join(vis_dir, f'{stem}.jpg'), vis)

            pbar.update(1)
        pbar.close()

    print(f'Inference done. Labels: {txt_dir}')
    print(f'Inference done. Overlays: {vis_dir}')
    print(f'Calibration info: {os.path.join(output_dir, "calibration_used.json")}')


if __name__ == '__main__':
    main()
