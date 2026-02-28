import os
import json
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image, ImageFile

from lib.datasets.kitti.kitti_utils import get_affine_transform

ImageFile.LOAD_TRUNCATED_IMAGES = True


class SimpleCalibration:
    """Minimal calibration adapter used by decode_helper."""

    def __init__(self, p2: np.ndarray):
        self.P2 = np.asarray(p2, dtype=np.float32).reshape(3, 4)
        self.fx = float(self.P2[0, 0])
        self.fy = float(self.P2[1, 1])
        self.cx = float(self.P2[0, 2])
        self.cy = float(self.P2[1, 2])
        self.tx = float(self.P2[0, 3])
        self.ty = float(self.P2[1, 3])

    def img_to_rect(self, u, v, depth):
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        x = (u * depth - self.cx * depth - self.tx) / max(self.fx, 1e-6)
        y = (v * depth - self.cy * depth - self.ty) / max(self.fy, 1e-6)
        z = depth
        return np.stack([x, y, z], axis=-1)

    def alpha2ry(self, alpha, u):
        ry = float(alpha) + np.arctan2(float(u) - self.cx, max(self.fx, 1e-6))
        while ry > np.pi:
            ry -= 2 * np.pi
        while ry < -np.pi:
            ry += 2 * np.pi
        return ry


class CustomCOCODataset(data.Dataset):
    def __init__(self, split, cfg):
        self.split = split
        self.root_dir = cfg.get('root_dir', '')
        self.images_dir = cfg.get('images_dir', os.path.join(self.root_dir, 'images'))
        self.coco_json = cfg.get('coco_json', os.path.join(self.root_dir, 'annotations.json'))

        with open(self.coco_json, 'r') as f:
            ds = json.load(f)

        self.images = sorted(ds.get('images', []), key=lambda x: str(x.get('file_name', '')))
        self.image_ids = [int(im['id']) for im in self.images]
        self.image_by_id = {int(im['id']): im for im in self.images}

        self.num_classes = int(cfg.get('num_classes', 3))
        self.max_objs = int(cfg.get('max_objs', 50))
        self.class_name = cfg.get('class_name', ['Pedestrian', 'Car', 'Cyclist'])

        self.resolution = np.array(cfg.get('resolution', [1280, 384]), dtype=np.int32)
        self.downsample = int(cfg.get('downsample', 32))
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.meanshape = cfg.get('meanshape', False)
        self.cls_mean_size = np.array([[1.76255119, 0.66068622, 0.84422524],
                                       [1.52563191462, 1.62856739989, 3.88311640418],
                                       [1.73698127, 0.59706367, 1.76282397]], dtype=np.float32)
        if not self.meanshape:
            self.cls_mean_size = np.zeros_like(self.cls_mean_size, dtype=np.float32)

        self.default_fx = float(cfg.get('default_fx', 1000.0))
        self.default_fy = float(cfg.get('default_fy', 1000.0))
        self.default_cx = cfg.get('default_cx', None)
        self.default_cy = cfg.get('default_cy', None)

    def __len__(self):
        return len(self.images)

    def _image_path(self, image_info):
        file_name = image_info.get('file_name', '')
        p = file_name if os.path.isabs(file_name) else os.path.join(self.images_dir, file_name)
        return p

    def _build_default_p2(self, w, h):
        cx = float(self.default_cx) if self.default_cx is not None else float(w) / 2.0
        cy = float(self.default_cy) if self.default_cy is not None else float(h) / 2.0
        return np.array([[self.default_fx, 0.0, cx, 0.0],
                         [0.0, self.default_fy, cy, 0.0],
                         [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)

    def _get_p2(self, image_info):
        if 'P2' in image_info and len(image_info['P2']) == 12:
            return np.array(image_info['P2'], dtype=np.float32).reshape(3, 4)
        w = int(image_info.get('width', self.resolution[0]))
        h = int(image_info.get('height', self.resolution[1]))
        return self._build_default_p2(w, h)

    def get_calib(self, img_id):
        image_info = self.image_by_id[int(img_id)]
        p2 = self._get_p2(image_info)
        return SimpleCalibration(p2)

    def get_sensor_modality(self, img_id):
        return 'custom'

    def get_sample_token(self, img_id):
        return str(img_id)

    def eval(self, results_dir, logger):
        logger.info('CustomCOCO eval is not implemented; predictions were exported to %s', results_dir)
        return 0.0

    def __getitem__(self, item):
        image_info = self.images[item]
        img_id = int(image_info['id'])
        img_path = self._image_path(image_info)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f'Missing image: {img_path}')

        img = Image.open(img_path).convert('RGB')
        img_size = np.array(img.size, dtype=np.float32)
        features_size = self.resolution // self.downsample

        center = img_size / 2.0
        crop_size = img_size
        _, trans_inv = get_affine_transform(center, crop_size, 0, self.resolution, inv=1)
        img = img.transform(tuple(self.resolution.tolist()),
                            method=Image.AFFINE,
                            data=tuple(trans_inv.reshape(-1).tolist()),
                            resample=Image.BILINEAR)

        img = np.array(img).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = img.transpose(2, 0, 1)

        p2 = self._get_p2(image_info).astype(np.float32)

        info = {
            'img_id': np.array(img_id, dtype=np.int64),
            'img_size': img_size.astype(np.float32),
            'bbox_downsample_ratio': (img_size / features_size).astype(np.float32),
        }

        img_t = torch.from_numpy(img).float()
        p2_t = torch.from_numpy(p2).float()
        return img_t, p2_t, img_t.clone(), info
