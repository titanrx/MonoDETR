import os
import json
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image, ImageFile

from lib.datasets.kitti.kitti_utils import get_affine_transform

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _ll_to_local_enu_m(lat, lon, lat0, lon0):
    """Approximate WGS84 lat/lon -> local ENU meters around (lat0, lon0)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    lat0 = float(lat0)
    lon0 = float(lon0)

    meters_per_deg_lat = 111132.92
    meters_per_deg_lon = 111412.84 * np.cos(np.deg2rad(lat0))
    east = (lon - lon0) * meters_per_deg_lon
    north = (lat - lat0) * meters_per_deg_lat
    return east.astype(np.float64), north.astype(np.float64)


def _normalize_h(H):
    H = np.asarray(H, dtype=np.float64)
    if abs(H[2, 2]) > 1e-9:
        H = H / H[2, 2]
    return H


def _estimate_focal_from_homography(H, cx, cy, f_min=200.0, f_max=8000.0, num=400):
    """Estimate focal length by minimizing planar homography metric constraints.

    Assumes square pixels, zero skew, known principal point.
    """
    H = _normalize_h(H)
    h1 = H[:, 0]
    h2 = H[:, 1]

    # Log-space search for robustness.
    fs = np.exp(np.linspace(np.log(f_min), np.log(f_max), int(num)))
    best_f = float(fs[0])
    best_e = float('inf')

    for f in fs:
        K = np.array([[f, 0.0, cx],
                      [0.0, f, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        K_inv = np.linalg.inv(K)
        v1 = K_inv @ h1
        v2 = K_inv @ h2
        e_ortho = float(np.dot(v1, v2))
        e_norm = float(np.linalg.norm(v1) - np.linalg.norm(v2))
        e = e_ortho * e_ortho + e_norm * e_norm
        if e < best_e:
            best_e = e
            best_f = float(f)

    return best_f, best_e


def _p2_from_planar_homography(H_world_to_img, image_w, image_h, cx=None, cy=None):
    """Recover a plausible camera matrix P from plane homography H = K [r1 r2 t]."""
    H = _normalize_h(H_world_to_img)
    cx = float(image_w) / 2.0 if cx is None else float(cx)
    cy = float(image_h) / 2.0 if cy is None else float(cy)

    f, fit_err = _estimate_focal_from_homography(H, cx=cx, cy=cy)
    K = np.array([[f, 0.0, cx],
                  [0.0, f, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    h1 = H[:, 0]
    h2 = H[:, 1]
    h3 = H[:, 2]

    lam1 = 1.0 / max(np.linalg.norm(K_inv @ h1), 1e-9)
    lam2 = 1.0 / max(np.linalg.norm(K_inv @ h2), 1e-9)
    lam = 0.5 * (lam1 + lam2)

    r1 = lam * (K_inv @ h1)
    r2 = lam * (K_inv @ h2)
    r3 = np.cross(r1, r2)
    R_approx = np.stack([r1, r2, r3], axis=1)
    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0

    t = lam * (K_inv @ h3)

    Rt = np.concatenate([R, t.reshape(3, 1)], axis=1)
    P = K @ Rt

    calib_info = {
        'method': 'homography_to_p2',
        'focal_px': float(f),
        'fit_error': float(fit_err),
        'cx': float(cx),
        'cy': float(cy),
    }
    return P.astype(np.float32), calib_info


def _homography_from_gps_points(points, lat0=None, lon0=None):
    """Estimate H(world->img) from correspondences using local ENU from GPS points."""
    pts = points or []
    if len(pts) < 4:
        return None

    if lat0 is None or lon0 is None:
        lat0 = float(pts[0]['gps_ll'][0])
        lon0 = float(pts[0]['gps_ll'][1])

    gps = np.array([p['gps_ll'] for p in pts], dtype=np.float64)
    img = np.array([p['img_xy'] for p in pts], dtype=np.float64)

    east, north = _ll_to_local_enu_m(gps[:, 0], gps[:, 1], lat0=lat0, lon0=lon0)
    world = np.stack([east, north], axis=1).astype(np.float64)

    # DLT via OpenCV if available.
    try:
        import cv2
        H, _ = cv2.findHomography(world, img, method=cv2.RANSAC)
    except Exception:
        H = None

    if H is None:
        return None
    return _normalize_h(H)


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

        # Optional homography-based calibration path.
        self.use_calibration_homography = bool(cfg.get('use_calibration_homography', False))
        self.calibration_json = cfg.get('calibration_json', None)
        self.prefer_computed_h = bool(cfg.get('prefer_computed_homography', True))

        self.homography_p2 = None
        self.calibration_info = {'method': 'default_p2'}
        if self.use_calibration_homography and self.calibration_json:
            self.homography_p2, self.calibration_info = self._build_p2_from_calibration_json(self.calibration_json)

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

    def _build_p2_from_calibration_json(self, path):
        with open(path, 'r') as f:
            d = json.load(f)

        # Use source resolution if available.
        if self.images:
            w = int(self.images[0].get('width', self.resolution[0]))
            h = int(self.images[0].get('height', self.resolution[1]))
        else:
            w, h = int(self.resolution[0]), int(self.resolution[1])

        computed = d.get('computed', {})
        H = None
        source = None

        if self.prefer_computed_h and 'H_world_to_img' in computed:
            H = np.asarray(computed['H_world_to_img'], dtype=np.float64)
            source = 'computed.H_world_to_img'
        elif self.prefer_computed_h and 'H_world_to_img_rowmajor' in computed:
            H = np.asarray(computed['H_world_to_img_rowmajor'], dtype=np.float64).reshape(3, 3)
            source = 'computed.H_world_to_img_rowmajor'

        if H is None:
            pts = d.get('points', [])
            lat0 = computed.get('lat0', None)
            lon0 = computed.get('lon0', None)
            H = _homography_from_gps_points(pts, lat0=lat0, lon0=lon0)
            source = 'points.gps_ll+img_xy'

        if H is None:
            p2 = self._build_default_p2(w, h)
            return p2, {'method': 'default_p2', 'reason': 'failed_to_estimate_homography'}

        cx = float(self.default_cx) if self.default_cx is not None else float(w) / 2.0
        cy = float(self.default_cy) if self.default_cy is not None else float(h) / 2.0
        p2, info = _p2_from_planar_homography(H, image_w=w, image_h=h, cx=cx, cy=cy)
        info['source'] = source
        return p2, info

    def _get_p2(self, image_info):
        if 'P2' in image_info and len(image_info['P2']) == 12:
            self.calibration_info = {'method': 'image_embedded_p2'}
            return np.array(image_info['P2'], dtype=np.float32).reshape(3, 4)

        if self.homography_p2 is not None:
            return self.homography_p2.astype(np.float32)

        w = int(image_info.get('width', self.resolution[0]))
        h = int(image_info.get('height', self.resolution[1]))
        self.calibration_info = {'method': 'default_p2'}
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
