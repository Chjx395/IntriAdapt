import os
from typing import *
from pathlib import Path
import math

import numpy as np
import torch
from PIL import Image
import cv2
import utils3d
import pipeline

from ..utils.geometry_numpy import focal_to_fov_numpy, norm3d
from ..utils.io import *
from ..utils.tools import timeit
# from moge.scripts.infer_w_fluxfill_outpainting import get_pad

def get_pad(side_len: int, ratio: float, align: int = 16) -> Tuple[int, int]:
    """Compute asymmetric per-side padding for a dimension.

    side_len: original width or height (pixels)
    ratio: desired pad ratio relative to side_len (e.g. 0.25 means pad ~25% of side_len on each side)
    align: required alignment for the padded total dimension (side_len + pad_before + pad_after) must be divisible by align

    Returns a tuple (pad_before, pad_after). We compute the minimal total pad >= 2*ceil(ratio*side_len)
    such that (side_len + total_pad) % align == 0, then split total_pad into two integers that differ by at most 1.
    This handles odd side_len and alignment requirements by allowing asymmetric padding.
    """
    import math
    desired_per_side = int(math.ceil(ratio * side_len))
    if align <= 1:
        return desired_per_side, desired_per_side

    min_total_pad = desired_per_side * 2
    total_pad = min_total_pad
    # increase total_pad until the total dimension meets alignment
    while (side_len + total_pad) % align != 0:
        total_pad += 1

    pad_before = total_pad // 2
    pad_after = total_pad - pad_before
    return pad_before, pad_after

def read_meta(path: Union[str, os.PathLike]) -> dict:
    import json
    with open(path, 'r') as f:
        meta = json.load(f)
    return meta

import numpy as np

def crop_to_align(image: np.ndarray, align: int = 16) -> np.ndarray:
    h, w = image.shape[:2]
    new_h = (h // align) * align
    new_w = (w // align) * align
    return image[:new_h, :new_w]

def add_outpainted_inf_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    pad_maps: Optional[Tuple[int, int, int, int, int, int]] = None,
    pad_ratio: float = 0.25,
    align: int = 16,
):
    """
    depth: (H, W) original depth map
    intrinsics: (3, 3) normalized intrinsics (unit image)
    returns:
        new_depth: (H', W') with border = +inf
        new_intrinsics: (3, 3) normalized intrinsics for padded image
    """

    orig_h, orig_w = depth.shape[:2]

    if pad_maps is not None:
        pad_l, pad_r, pad_t, pad_b = pad_maps
        H_new = orig_h + pad_t + pad_b
        W_new = orig_w + pad_l + pad_r
    else:
        # 对称 padding（如果你 get_pad 以后想支持非对称，这里也能扩展）
        pad_l, pad_r = get_pad(orig_w, pad_ratio, align)
        pad_t, pad_b = get_pad(orig_h, pad_ratio, align)

        H_new = orig_h + pad_t + pad_b
        W_new = orig_w + pad_l + pad_r

    # ---------- 1. depth padding ----------
    new_depth = np.full((H_new, W_new), np.inf, dtype=depth.dtype)
    new_depth[pad_t:pad_t + orig_h, pad_l:pad_l + orig_w] = depth

    # ---------- 2. intrinsics 更新（normalized） ----------
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # 原始 principal point 的 pixel 坐标
    cx_pix = cx * orig_w
    cy_pix = cy * orig_h

    # padding 后的 pixel 坐标
    cx_pix_new = cx_pix + pad_l
    cy_pix_new = cy_pix + pad_t

    # 重新归一化
    cx_new = cx_pix_new / W_new
    cy_new = cy_pix_new / H_new

    # focal length 在“角度意义”上不变，但 normalized 需要重标定
    fx_new = fx * orig_w / W_new
    fy_new = fy * orig_h / H_new

    new_intrinsics = intrinsics.copy()
    new_intrinsics[0, 0] = fx_new
    new_intrinsics[1, 1] = fy_new
    new_intrinsics[0, 2] = cx_new
    new_intrinsics[1, 2] = cy_new

    return new_depth, new_intrinsics, (pad_l, pad_r, pad_t, pad_b, orig_w, orig_h)

def add_cropped_inf_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    outpainted: bool = False,
    pad_ratio: float = 0.25,
    align: int = 16,
):
    """
    depth: (H, W) original depth map
    intrinsics: (3, 3) normalized intrinsics (unit image)
    returns:
        new_depth: (H', W') with border = +inf
        new_intrinsics: (3, 3) normalized intrinsics for padded image
    """

    orig_h, orig_w = depth.shape[:2]
    new_h, new_w = orig_h, orig_w

    while new_h % align != 0:
        new_h -= 1
    while new_w % align != 0:
        new_w -= 1

    pad_left, pad_right = get_pad(new_w, 0.25, 16)
    pad_top, pad_bottom = get_pad(new_h, 0.25, 16)
    depth = depth.copy()
    depth = depth[pad_top:new_h - pad_bottom, pad_left:new_w - pad_right]

    H0, W0 = orig_h, orig_w
    H1 = new_h - pad_top - pad_bottom
    W1 = new_w - pad_left - pad_right

    K = intrinsics.copy()
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # scale
    K[0, 0] = fx * (W0 / W1)
    K[1, 1] = fy * (H0 / H1)

    # shift + renormalize
    K[0, 2] = (cx * W0 - pad_left) / W1
    K[1, 2] = (cy * H0 - pad_top)  / H1
        
    if outpainted:
        return add_outpainted_inf_depth(
            depth,
            K,
            pad_maps=(pad_left, pad_right, pad_top, pad_bottom),
            pad_ratio=pad_ratio,
            align=align,
        )  #

    return depth, K, (pad_left, pad_right, pad_top, pad_bottom, *depth.shape[:2]) # no padding info

def cosine_blend_old(background, foreground, bbox, blend_width=128):
    """
    Fuse a foreground image onto a background image with cosine-like blending.

    Args:
        background: PIL Image, the background image
        foreground: PIL Image, the image to crop foreground from
        bbox: tuple (x_min, y_min, x_max, y_max), bounding box coordinates
        blend_width: int, width of the blending region in pixels

    Returns:
        PIL Image, the fused image
    """
    # Convert images to numpy arrays for easier manipulation
    bg_array = background.astype(float)
    fg_array = foreground.astype(float)

    # Extract bbox coordinates
    x_min, y_min, x_max, y_max = bbox

    # Crop the foreground according to bbox
    # cropped_fg = fg_array[y_min:y_max, x_min:x_max]
    cropped_fg = foreground

    # Create a copy of the background to modify
    result = bg_array.copy()

    # Calculate the dimensions of the cropped foreground
    fg_height, fg_width = cropped_fg.shape[:2]

    # Make sure the foreground fits within the background
    bg_height, bg_width = bg_array.shape[:2]
    if y_min + fg_height > bg_height or x_min + fg_width > bg_width:
        raise ValueError("Foreground with bbox doesn't fit into the background")

    # Create blend mask using cosine function
    # The mask will be 1 in the center and fade to 0 at the edges
    y_mask = np.ones((fg_height, 1))
    x_mask = np.ones((1, fg_width))

    blend_width = min(blend_width, fg_height // 2, fg_width // 2)

    # Apply cosine blending on the edges
    if blend_width > 0:
        # Create vertical blend
        for i in range(blend_width):
            # Top edge: cosine transition from 0 to 1
            y_mask[i, 0] = 0.5 * (1 - np.cos(np.pi * i / blend_width))
            # Bottom edge: cosine transition from 1 to 0
            y_mask[fg_height - i - 1, 0] = 0.5 * (1 - np.cos(np.pi * i / blend_width))

        # Create horizontal blend
        for i in range(blend_width):
            # Left edge: cosine transition from 0 to 1
            x_mask[0, i] = 0.5 * (1 - np.cos(np.pi * i / blend_width))
            # Right edge: cosine transition from 1 to 0
            x_mask[0, fg_width - i - 1] = 0.5 * (1 - np.cos(np.pi * i / blend_width))

    # Combine the masks
    blend_mask = y_mask @ x_mask  # Outer product to create 2D mask

    # Ensure mask has same number of channels as images if needed
    if len(bg_array.shape) == 3 and len(blend_mask.shape) == 2:
        blend_mask = np.expand_dims(blend_mask, axis=2)
        blend_mask = np.repeat(blend_mask, bg_array.shape[2], axis=2)

    # Apply the blending
    result[y_min : y_min + fg_height, x_min : x_min + fg_width] = (
        cropped_fg * blend_mask
        + bg_array[y_min : y_min + fg_height, x_min : x_min + fg_width]
        * (1 - blend_mask)
    )

    # Convert back to uint8 for PIL
    result = np.clip(result, 0, 255).astype(np.uint8)

    return result

def check_pc_from_d_intri(depth: np.ndarray, intrinsics: np.ndarray, name: str = 'test.ply'):
    pts = utils3d.np.depth_map_to_point_map(depth, intrinsics=intrinsics)
    # 自定义写ply
    def write_point_cloud_ply(filename, points, colors=None):
        with open(filename, 'w') as f:
            f.write('ply\n')
            f.write('format ascii 1.0\n')
            f.write(f'element vertex {points.shape[0]}\n')
            f.write('property float x\n')
            f.write('property float y\n')
            f.write('property float z\n')
            if colors is not None:
                f.write('property uchar red\n')
                f.write('property uchar green\n')
                f.write('property uchar blue\n')
            f.write('end_header\n')
            for i in range(points.shape[0]):
                if colors is not None:
                    f.write(f'{points[i,0]} {points[i,1]} {points[i,2]} {colors[i,0]} {colors[i,1]} {colors[i,2]}\n')
                else:
                    f.write(f'{points[i,0]} {points[i,1]} {points[i,2]}\n')

    write_point_cloud_ply(name, pts.reshape(-1, 3), colors=None)
    

class EvalDataLoaderPipeline:

    def __init__(
        self, 
        path: str, 
        width: int, 
        height: int, 
        split: int = '.index.txt', 
        drop_max_depth: float = 1000., 
        num_load_workers: int = 4, 
        num_process_workers: int = 8, 
        include_segmentation: bool = False, 
        include_normal: bool = False,
        depth_to_normal: bool = False,
        max_segments: int = 100,
        min_seg_area: int = 1000,
        depth_unit: str = None,
        has_sharp_boundary = False,
        subset: int = None,
        even_sample: bool = False,
        even_sample_count: Optional[int] = None,
        eval_outpainted: bool = False,
        eval_whitefilled: bool = False,
        eval_outpainted_ori: bool = False,
        eval_copy: bool = False,
        eval_blend: bool = False,
        eval_crop: bool = False,
        eval_stereo: bool = False,   # 新增 stereo flag
        apply_fov_trans: bool = False,
        infer_fov: Optional[float] = None,
        tgt_fov: Optional[float] = None,
        fov_transform_mode: str = 'crop_resize',
        pad_maps: dict = None,
        ori_fov: bool = False,
    ):
        filenames = Path(path).joinpath(split).read_text(encoding='utf-8').splitlines()
        filenames = filenames[::subset]
        self.width = width
        self.height = height
        self.drop_max_depth = drop_max_depth
        self.path = Path(path)
        self.filenames = filenames
        self.include_segmentation = include_segmentation
        self.include_normal = include_normal
        self.max_segments = max_segments
        self.min_seg_area = min_seg_area
        self.depth_to_normal = depth_to_normal
        self.depth_unit = depth_unit
        self.has_sharp_boundary = has_sharp_boundary
        self.eval_outpainted = eval_outpainted
        self.eval_whitefilled = eval_whitefilled
        self.eval_outpainted_ori = eval_outpainted_ori
        self.eval_copy = eval_copy
        self.eval_blend = eval_blend
        self.eval_crop = eval_crop
        self.eval_stereo = eval_stereo
        self.apply_fov_trans = apply_fov_trans
        self.infer_fov = infer_fov
        self.tgt_fov = tgt_fov
        self.fov_transform_mode = fov_transform_mode
        self.ori_fov = ori_fov
        self.pad_maps = pad_maps if pad_maps is not None else {}
        self._ray_map_cache = {}
        self._ray_length_cache = {}
        self._ray_cache_max_entries = 128
        self.is_padded = self.eval_outpainted or self.eval_copy or self.eval_blend or self.eval_whitefilled or self.eval_outpainted_ori
        # even sampling: if enabled and even_sample_count is provided, the generator will yield
        # indices evenly spaced across the dataset so the first `even_sample_count` yields
        # cover the dataset uniformly.
        self.even_sample = even_sample
        self.even_sample_count = even_sample_count
        if self.even_sample and self.even_sample_count is not None and self.even_sample_count > 0:
            k = min(self.even_sample_count, len(self))
            # use linspace to pick k indices evenly in [0, N-1]
            inds = np.linspace(0, len(self) - 1, num=k, endpoint=True, dtype=np.int64)
            # ensure unique and within range
            inds = np.clip(inds, 0, len(self) - 1)
            self.inds = inds.tolist()
            print(f"Use even sample: {inds.tolist()}")

        if self.is_padded:
            assert len(self.pad_maps) == 6, "pad_maps must be provided for eval_outpainted=True"
        assert not (self.eval_outpainted and self.eval_copy), "eval_outpainted and eval_copy cannot be both True"
        assert not (self.eval_outpainted and self.eval_blend), "eval_outpainted and eval_blend cannot be both True"
        assert not (self.eval_copy and self.eval_blend), "eval_copy and eval_blend cannot be both True"
        assert not (self.eval_outpainted and self.eval_whitefilled), "eval_outpainted and eval_whitefilled cannot be both True"

        if self.eval_outpainted_ori:
            assert self.eval_crop, "eval_outpainted_ori only makes sense when eval_crop is True, since it reads the outpainted image based on cropped image"
        # stereo 依赖 outpainted 图，暂不允许与 copy/blend 同时使用
        if self.eval_stereo:
            assert not (self.is_padded), "eval_stereo cannot be combined with eval_copy/eval_blend/eval_outpainted for now, since stereo eval relies on outpainted images as auxiliary input"

        self.rng = np.random.default_rng(seed=0)

        self.pipeline = pipeline.Sequential([ # NOTE: multithreading could cause order issue
            self._generator,
            pipeline.Parallel([self._load_instance] * num_load_workers),
            pipeline.Parallel([self._process_instance] * num_process_workers),
            pipeline.Buffer(4)
        ])

    def _store_ray_cache(self, cache: dict, key: tuple, value: np.ndarray) -> None:
        if len(cache) >= self._ray_cache_max_entries:
            cache.clear()
        cache[key] = value

    def __len__(self):
        return math.ceil(len(self.filenames)) 

    def _generator(self):
        N = len(self.filenames)
        if self.even_sample and self.even_sample_count is not None and self.even_sample_count > 0:
            for idx in self.inds:
                yield int(idx)
        else:
            for idx in range(N):
                yield idx
    
    def _load_instance(self, idx):
        if idx >= len(self.filenames):
            return None
        
        path = self.path.joinpath(self.filenames[idx])

        instance = {
            'filename': self.filenames[idx],
            'width': self.width,
            'height': self.height,
        }

        depth = read_depth(Path(path, 'depth.png'))  # ignore depth unit from depth file, use config instead
        meta = read_meta(Path(path, 'meta.json'))
        instance['intrinsics'] = np.array(meta['intrinsics'], dtype=np.float32)
        for pose_key in ('extrinsics', 'extrinsic', 'pose', 'camera_pose', 'cam2world', 'world2cam', 'c2w', 'w2c'):
            if pose_key in meta:
                pose = np.array(meta[pose_key], dtype=np.float32)
                assert pose.shape == (4, 4), f"{pose_key} must be 4x4, got {pose.shape} for {path}"
                instance[pose_key] = pose
        
        # check_pc_from_d_intri(depth, instance['intrinsics'], name=f'{idx}_test1.ply')

        if self.eval_crop:
            depth, instance['intrinsics'], ori_pad_maps = add_cropped_inf_depth(
                depth, instance['intrinsics'], outpainted=(self.is_padded))
        elif self.is_padded:
            # Note: here outpainted the depth image, whose size could be different from self.width/height
            depth, instance['intrinsics'], ori_pad_maps = add_outpainted_inf_depth(
                depth, instance['intrinsics'])
        elif self.eval_stereo:
            _, _, ori_pad_maps = add_outpainted_inf_depth(
                depth, instance['intrinsics'])  # 计算出 outpainted 以后的 intrinsics 和 padding info，但不修改 depth，因为 stereo eval 不裁剪 GT depth，只提供 outpainted 图作为辅助输入
        else:
            ori_pad_maps = None
        instance['ori_pad_maps'] = ori_pad_maps
        # check_pc_from_d_intri(depth, instance['intrinsics'], name=f'{idx}_test2.ply')

        image_name = 'image_cropped.png' if self.eval_crop else 'image.jpg'
        outpainted_image_name = 'image_cropped_outpainted.png' if self.eval_crop else 'image_outpainted.png'

        def check_path_exists(path, name, idx):
            if not os.path.exists(str(Path(path, name))):
                print(f"Warning: {name} not found for {path}, give up idx {idx}")
                return False
            return True
        
        if self.eval_stereo:
            # 双目：同时加载原图和 outpainted 图；image 保持为原图，aux 为 outpainted
            if not check_path_exists(path, image_name, idx):
                return None
            if not check_path_exists(path, outpainted_image_name, idx):
                return None
            instance['image'] = read_image(Path(path, image_name))
            instance['image_aux'] = read_image(Path(path, outpainted_image_name))
            instance['image_path'] = str(Path(path, image_name))
        elif self.is_padded:
            if not check_path_exists(path, outpainted_image_name, idx):
                return None
            instance['image'] = read_image(Path(path, outpainted_image_name))
            instance['image_path'] = str(Path(path, outpainted_image_name))
            if self.eval_whitefilled:
                wf_image_path = Path(path, 'image_cropped_whitefilled.png')
                if not check_path_exists(path, 'image_cropped_whitefilled.png', idx):
                    return None
                instance['image'] = read_image(wf_image_path)
                instance['image_path'] = str(wf_image_path)
            elif self.eval_outpainted_ori:
                ori_image = read_image(Path(path, 'image.jpg')) # ori image before crop
                # 可能要调整大小适应模型需要
                new_image = crop_to_align(ori_image, align=16)
                instance['image'] = new_image
                instance['image_path'] = str(Path(path, 'image.jpg'))
            elif self.eval_copy or self.eval_blend:
                ori_image = read_image(Path(path, image_name))
                pad_l, pad_r, pad_t, pad_b, orig_w, orig_h = ori_pad_maps
                h, w, _ = instance['image'].shape
                assert h==orig_h + pad_t + pad_b and w==orig_w + pad_l + pad_r, \
                    f"Size mismatch for copy eval: expected ({orig_w + pad_l + pad_r}, {orig_h + pad_t + pad_b}), got ({w}, {h})"
                assert ori_image.shape[0]==orig_h and ori_image.shape[1]==orig_w, \
                    f"Original image size mismatch for copy eval: expected ({orig_w}, {orig_h}), got ({ori_image.shape[1]}, {ori_image.shape[0]})"
                valid_h = slice(pad_t, h - pad_b if pad_b > 0 else h)
                valid_w = slice(pad_l, w - pad_r if pad_r > 0 else w)

                if self.eval_copy:
                    instance['image'][valid_h, valid_w] = ori_image
                else: # blend
                    instance['image'] = cosine_blend_old(
                        background=instance['image'],
                        foreground=ori_image,
                        bbox=(pad_l, pad_t, pad_l + orig_w, pad_t + orig_h),
                        blend_width=128,
                    )
        else:
            if not check_path_exists(path, image_name, idx):
                return None
            instance['image'] = read_image(Path(path, image_name))
            instance['image_path'] = str(Path(path, image_name))

        assert depth.shape[1] == instance['image'].shape[1] and depth.shape[0] == instance['image'].shape[0], \
            f"Depth size mismatch: expected ({instance['image'].shape[1]}, {instance['image'].shape[0]}), got ({depth.shape[1]}, {depth.shape[0]})"
        
        instance.update({
            'depth': np.nan_to_num(depth, nan=1, posinf=1, neginf=1),
            'depth_mask': np.isfinite(depth),
            'depth_mask_inf': np.isinf(depth),
        })

        if self.include_segmentation:
            segmentation_mask, segmentation_labels = read_segmentation(Path(path,'segmentation.png'))
            # Align segmentation mask with depth/image handling:
            # - if eval_crop: crop segmentation the same way depth was cropped in add_cropped_inf_depth
            # - if is_padded (outpainted): pad segmentation into the outpainted canvas
            seg_proc = segmentation_mask
            try:
                if self.eval_crop and ori_pad_maps is not None:
                    # ori_pad_maps from add_cropped_inf_depth: (pad_left, pad_right, pad_top, pad_bottom, H1, W1)
                    pad_l, pad_r, pad_t, pad_b, *rest = ori_pad_maps
                    if len(rest) == 2:
                        H1, W1 = rest
                        seg_proc = segmentation_mask[pad_t: pad_t + H1, pad_l: pad_l + W1]
                elif self.is_padded and ori_pad_maps is not None:
                    # ori_pad_maps from add_outpainted_inf_depth: (pad_l, pad_r, pad_t, pad_b, orig_w, orig_h)
                    pad_l, pad_r, pad_t, pad_b, orig_w, orig_h = ori_pad_maps
                    H_new = orig_h + pad_t + pad_b
                    W_new = orig_w + pad_l + pad_r
                    seg_canvas = np.zeros((H_new, W_new), dtype=segmentation_mask.dtype)
                    seg_canvas[pad_t: pad_t + orig_h, pad_l: pad_l + orig_w] = segmentation_mask
                    seg_proc = seg_canvas
            except Exception:
                # fallback: keep original segmentation if anything unexpected
                seg_proc = segmentation_mask

            instance.update({
                'segmentation_mask': seg_proc,
                'segmentation_labels': segmentation_labels,
            })
        

        return instance

    def _process_instance(self, instance: dict):
        if instance is None:
            return None
        
        image, depth, depth_mask, intrinsics = instance['image'], instance['depth'], instance['depth_mask'], instance['intrinsics']
        segmentation_mask, segmentation_labels = instance.get('segmentation_mask', None), instance.get('segmentation_labels', None)

        raw_height, raw_width = image.shape[:2]
        raw_horizontal, raw_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
        raw_pixel_w, raw_pixel_h = raw_horizontal / raw_width, raw_vertical / raw_height
        if self.ori_fov:
            tgt_width, tgt_height = raw_width, raw_height
        else:
            tgt_width, tgt_height = instance['width'], instance['height']
        tgt_aspect = tgt_width / tgt_height

        # set expected target view field
        tgt_horizontal = min(raw_horizontal, raw_vertical * tgt_aspect)
        tgt_vertical = tgt_horizontal / tgt_aspect

        # set target view direction
        cu, cv = 0.5, 0.5
        direction = utils3d.np.unproject_cv(np.array([[cu, cv]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=intrinsics)[0]
        R = utils3d.np.rotation_matrix_from_vectors(direction, np.array([0, 0, 1], dtype=np.float32))

        # restrict target view field within the raw view
        corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
        corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1) @ (np.linalg.inv(intrinsics).T @ R.T)   # corners in viewport's camera plane
        corners = corners[:, :2] / corners[:, 2:3]

        warp_horizontal, warp_vertical = abs(1.0 / intrinsics[0, 0]), abs(1.0 / intrinsics[1, 1])
        for i in range(4):
            intersection, _ = utils3d.np.ray_intersection(
                np.array([0., 0.]), np.array([[tgt_aspect, 1.0], [tgt_aspect, -1.0]]),
                corners[i - 1], corners[i] - corners[i - 1],
            )
            warp_horizontal, warp_vertical = min(warp_horizontal, 2 * np.abs(intersection[:, 0]).min()), min(warp_vertical, 2 * np.abs(intersection[:, 1]).min())
        tgt_horizontal, tgt_vertical = min(tgt_horizontal, warp_horizontal), min(tgt_vertical, warp_vertical)

        # get target view intrinsics
        fx, fy = 1.0 / tgt_horizontal, 1.0 / tgt_vertical
        tgt_intrinsics = utils3d.np.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).astype(np.float32)
        
        # do homogeneous transformation with the rotation and intrinsics
        # 4.1 The image and depth is resized first to approximately the same pixel size as the target image with PIL's antialiasing resampling
        tgt_pixel_w, tgt_pixel_h = tgt_horizontal / tgt_width, tgt_vertical / tgt_height        # (should be exactly the same for x and y axes)
        rescaled_w, rescaled_h = int(raw_width * raw_pixel_w / tgt_pixel_w), int(raw_height * raw_pixel_h / tgt_pixel_h)
        image = np.array(Image.fromarray(image).resize((rescaled_w, rescaled_h), Image.Resampling.LANCZOS))
        image_aux = instance.get('image_aux', None)
        if image_aux is not None:
            image_aux = np.array(Image.fromarray(image_aux).resize((rescaled_w, rescaled_h), Image.Resampling.LANCZOS))
        else:
            image_aux = None

        depth, depth_mask = utils3d.np.masked_nearest_resize(depth, mask=depth_mask, size=(rescaled_h, rescaled_w))
        raw_ray_length_key = (rescaled_h, rescaled_w, intrinsics.tobytes())
        if raw_ray_length_key in self._ray_length_cache:
            raw_ray_length = self._ray_length_cache[raw_ray_length_key]
        else:
            raw_uv = utils3d.np.uv_map(rescaled_h, rescaled_w)
            raw_ray = utils3d.np.unproject_cv(raw_uv, np.ones_like(raw_uv[:, :, 0]), intrinsics=intrinsics)
            raw_ray_length = norm3d(raw_ray)
            self._store_ray_cache(self._ray_length_cache, raw_ray_length_key, raw_ray_length)
        distance = depth * raw_ray_length
        segmentation_mask = cv2.resize(segmentation_mask, (rescaled_w, rescaled_h), interpolation=cv2.INTER_NEAREST) if segmentation_mask is not None else None

        # 4.2 calculate homography warping
        transform = intrinsics @ np.linalg.inv(R) @ np.linalg.inv(tgt_intrinsics)
        uv_tgt = utils3d.np.uv_map(tgt_height, tgt_width)
        pts = np.concatenate([uv_tgt, np.ones((tgt_height, tgt_width, 1), dtype=np.float32)], axis=-1) @ transform.T
        uv_remap = pts[:, :, :2] / (pts[:, :, 2:3] + 1e-12)
        pixel_remap = utils3d.np.uv_to_pixel(uv_remap, (rescaled_h, rescaled_w)).astype(np.float32)
        
        tgt_image = cv2.remap(image, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_LINEAR)
        tgt_distance = cv2.remap(distance, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST)
        ray_key = (tgt_height, tgt_width, tgt_intrinsics.tobytes())
        if ray_key in self._ray_map_cache:
            tgt_ray = self._ray_map_cache[ray_key]
        else:
            tgt_ray = utils3d.np.unproject_cv(uv_tgt, np.ones_like(uv_tgt[:, :, 0]), intrinsics=tgt_intrinsics)
            self._store_ray_cache(self._ray_map_cache, ray_key, tgt_ray)
        if ray_key in self._ray_length_cache:
            tgt_ray_length = self._ray_length_cache[ray_key]
        else:
            tgt_ray_length = norm3d(tgt_ray)
            self._store_ray_cache(self._ray_length_cache, ray_key, tgt_ray_length)
        tgt_depth = tgt_distance / (tgt_ray_length + 1e-12)
        tgt_depth_mask = cv2.remap(depth_mask.astype(np.uint8), pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST) > 0
        tgt_segmentation_mask = cv2.remap(segmentation_mask, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_NEAREST) if segmentation_mask is not None else None
        # remap aux image if available
        if image_aux is not None:
            tgt_image_aux = cv2.remap(image_aux, pixel_remap[:, :, 0], pixel_remap[:, :, 1], cv2.INTER_LINEAR)
        else:
            tgt_image_aux = None

        # drop depth greater than drop_max_depth
        max_depth = np.nanquantile(np.where(tgt_depth_mask, tgt_depth, np.nan), 0.01) * self.drop_max_depth
        tgt_depth_mask &= tgt_depth <= max_depth
        tgt_depth = np.nan_to_num(tgt_depth, nan=0.0)

        if self.depth_unit is not None:
            tgt_depth *= self.depth_unit
        
        if not np.any(tgt_depth_mask):
            # always make sure that mask is not empty, otherwise the loss calculation will crash
            tgt_depth_mask = np.ones_like(tgt_depth_mask)
            tgt_depth = np.ones_like(tgt_depth)
            instance['label_type'] = 'invalid'
        
        tgt_pts = tgt_ray * tgt_depth[..., None] # NOTE: should move after fov transformation if applied

        if self.is_padded:
            # Need padding for json config, so that EvalDataLoaderPipeline loads outpainted images 
            # and padded GT depths, the latter should further be cropped during metric computation.
            
            # Mask padded regions for outpainted evaluation
            pad_l, pad_r, pad_t, pad_b, orig_w, orig_h = self.pad_maps

            h, w = tgt_depth.shape
            valid_h = slice(pad_t, h - pad_b if pad_b > 0 else h)
            valid_w = slice(pad_l, w - pad_r if pad_r > 0 else w)

            valid_mask = np.zeros_like(tgt_depth_mask)
            valid_mask[valid_h, valid_w] = True

            tgt_depth[~valid_mask] = 0.0
            tgt_depth_mask &= valid_mask

        # --- optional: apply fov transformation by center-crop + resize ---
        outpaint_mask = None
        if self.apply_fov_trans:
            # work on copies
            H, W = tgt_image.shape[:2]
            K = tgt_intrinsics.copy()
            fx_pix_old = K[0, 0] * W
            fy_pix_old = K[1, 1] * H
            cx_pix_old = K[0, 2] * W
            cy_pix_old = K[1, 2] * H

            # helper to compute new intrinsics given desired horizontal fov (degrees)
            def compute_fx_pix_for_fov(fov_deg):
                rad = fov_deg * np.pi / 180.0
                return (W * 0.5) / math.tan(rad / 2.0)
            
            def compute_fov_for_fx_pix(fx_pix):
                rad = 2.0 * math.atan((W * 0.5) / fx_pix)
                return rad * 180.0 / np.pi

            # print(f"fov_x: {compute_fov_for_fx_pix(fx_pix_old)}, dataPath: {instance['image_path']}")

            # Two modes supported:
            # - 'crop_resize' (default): perform center-crop + resize the image/depth and update intrinsics accordingly (existing behavior)
            # - 'intrinsics_only': only modify intrinsics to reflect the requested fov, do not crop/resize image or depth. For tgt_fov, we zero out label pixels outside the tgt crop region.
            if self.fov_transform_mode == 'crop_resize':
                # 1) infer_fov -> transform image and intrinsics
                if self.infer_fov is not None:
                    fx_pix_new_inf = compute_fx_pix_for_fov(self.infer_fov)
                    # keep fy/fx pixel ratio
                    if fx_pix_old == 0:
                        raise ValueError("old fx is zero")
                    fy_pix_new_inf = fx_pix_new_inf * (fy_pix_old / fx_pix_old)
                    s_inf = fx_pix_old / fx_pix_new_inf
                    if s_inf < 1.0:
                        crop_w = max(1, int(round(W * s_inf)))
                        crop_h = max(1, int(round(H * s_inf)))
                    else:
                        # requires zoom-out (not supported here)
                        print(f"Warning: infer_fov {self.infer_fov} requires zoom-out which is not supported, skipping fov transformation")
                        crop_w, crop_h = W, H
                        fx_pix_new_inf = fx_pix_old
                        fy_pix_new_inf = fy_pix_old

                    left = (W - crop_w) // 2
                    top = (H - crop_h) // 2
                    # crop & resize image
                    pil = Image.fromarray(tgt_image)
                    cropped = pil.crop((left, top, left + crop_w, top + crop_h))
                    resized = cropped.resize((W, H), resample=Image.Resampling.LANCZOS)
                    tgt_image = np.array(resized)
                    # update intrinsics (normalized)
                    fx_norm_new = fx_pix_new_inf / W
                    fy_norm_new = fy_pix_new_inf / H
                    new_cx_pix = (cx_pix_old - left) * (W / crop_w)
                    new_cy_pix = (cy_pix_old - top) * (H / crop_h)
                    K[0, 0] = fx_norm_new
                    K[1, 1] = fy_norm_new
                    K[0, 2] = new_cx_pix / W
                    K[1, 2] = new_cy_pix / H
                    tgt_intrinsics = K
                    # Also apply the same crop+resize to depth and mask so labels align with the image transform
                    depth_crop_inf = tgt_depth[top: top + crop_h, left: left + crop_w]
                    mask_crop_inf = tgt_depth_mask[top: top + crop_h, left: left + crop_w]
                    depth_resized_inf, mask_resized_inf = utils3d.np.masked_nearest_resize(depth_crop_inf, mask=mask_crop_inf, size=(H, W))
                    tgt_depth = depth_resized_inf
                    tgt_depth_mask = mask_resized_inf
                    # also resize segmentation (nearest)
                    if tgt_segmentation_mask is not None:
                        seg_crop_inf = tgt_segmentation_mask[top: top + crop_h, left: left + crop_w]
                        tgt_segmentation_mask = cv2.resize(seg_crop_inf, (W, H), interpolation=cv2.INTER_NEAREST)

                
                if self.tgt_fov is not None:
                    fx_pix_new_tgt = compute_fx_pix_for_fov(self.tgt_fov)
                    if fx_pix_old == 0:
                        raise ValueError("old fx is zero")
                    fy_pix_new_tgt = fx_pix_new_tgt * (fy_pix_old / fx_pix_old)
                    s_tgt = fx_pix_old / fx_pix_new_tgt
                    assert self.tgt_fov <= self.infer_fov, "tgt_fov should be smaller than infer_fov, otherwise it requires zoom-out which is not supported"
                    if s_tgt >= 1.0:
                        print(f"Warning: tgt_fov {self.tgt_fov} requires zoom-out which is not supported, skipping fov transformation")
                        s_tgt = 1.0
                    crop_w_t = max(1, int(round(W * s_tgt)))
                    crop_h_t = max(1, int(round(H * s_tgt)))
                    left_t = (W - crop_w_t) // 2
                    top_t = (H - crop_h_t) // 2

                    # For each pixel in infer-crop, check if its center lies within tgt crop bbox
                    # Use pixel centers: x = left + x_idx + 0.5
                    xs = (np.arange(crop_w) + 0.5) + left
                    ys = (np.arange(crop_h) + 0.5) + top
                    # create grid
                    gx, gy = np.meshgrid(xs, ys)
                    in_x = (gx >= left_t) & (gx < (left_t + crop_w_t))
                    in_y = (gy >= top_t) & (gy < (top_t + crop_h_t))
                    mask_infer_crop = (in_x & in_y).astype(np.uint8)

                    # Resize mask_infer_crop from (crop_h, crop_w) to (H, W)
                    # use nearest to keep boolean mapping
                    mask_resized = cv2.resize(mask_infer_crop, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

                    # Apply mask: where mask_resized is False, zero out depth and unset mask
                    tgt_depth = np.where(mask_resized, tgt_depth, 0.0)
                    tgt_depth_mask = tgt_depth_mask & mask_resized
                    # prepare outpaint mask: fill region should be white (255), keep region black (0)
                    # mask_resized True == inside tgt_fov (keep); invert for outpaint fill
                    outpaint_mask = (~mask_resized).astype(np.uint8) * 255
            
            elif self.fov_transform_mode == 'crop':
                if self.infer_fov is not None:
                    # 1. 计算目标 FoV 下对应的裁剪尺寸
                    # 根据公式：fov = 2 * atan(W / (2 * fx)) -> W_new = 2 * fx * tan(fov / 2)
                    rad = self.infer_fov * np.pi / 180.0
                    crop_w = int(round(2.0 * fx_pix_old * math.tan(rad / 2.0)))
                    # 保持原有的宽高比确定 crop_h
                    crop_h = int(round(crop_w * (H / W)))

                    # 防止越界（只能裁剪，不能外扩）
                    crop_w = min(W, crop_w)
                    crop_h = min(H, crop_h)
                    if crop_w == W and crop_h == H:
                        print(f"Warning: infer_fov {self.infer_fov} requires zoom-out which is not supported, skipping fov transformation")

                    # 2. 计算裁剪框边界
                    left = (W - crop_w) // 2
                    top = (H - crop_h) // 2
                    right = left + crop_w
                    bottom = top + crop_h

                    # 3. 执行裁剪 (不进行 Resize)
                    tgt_image = tgt_image[top:bottom, left:right]
                    tgt_depth = tgt_depth[top:bottom, left:right]
                    tgt_depth_mask = tgt_depth_mask[top:bottom, left:right]
                    if tgt_segmentation_mask is not None:
                        tgt_segmentation_mask = tgt_segmentation_mask[top:bottom, left:right]

                    # 4. 更新内参 K
                    # 焦距 fx_pix 不变，但因为图像尺寸变为 (crop_h, crop_w)，
                    # 归一化内参需要除以新的尺寸
                    new_H, new_W = crop_h, crop_w
                    
                    new_fx_norm = fx_pix_old / new_W
                    new_fy_norm = fy_pix_old / new_H
                    
                    # 主点位置更新：相对于新图像左上角的偏移
                    new_cx_pix = cx_pix_old - left
                    new_cy_pix = cy_pix_old - top
                    
                    K[0, 0] = new_fx_norm
                    K[1, 1] = new_fy_norm
                    K[0, 2] = new_cx_pix / new_W
                    K[1, 2] = new_cy_pix / new_H

                    tgt_intrinsics = K
                    # 更新当前上下文的 H, W 供后续使用
                    H, W = new_H, new_W
                if self.tgt_fov is not None:    
                    # 1. 计算 tgt_fov 对应的像素尺寸 (基于原始 fx_pix_old)
                    rad_t = self.tgt_fov * np.pi / 180.0
                    crop_w_t = int(round(2.0 * fx_pix_old * math.tan(rad_t / 2.0)))
                    crop_h_t = int(round(crop_w_t * (H / W))) # 这里的H, W已经是上一步infer_fov后的尺寸

                    # 确保 tgt_fov 小于等于 infer_fov
                    crop_w_t = min(W, crop_w_t)
                    crop_h_t = min(H, crop_h_t)
                    assert crop_w_t <= W and crop_h_t <= H, "tgt_fov should be smaller than or equal to infer_fov, otherwise it requires zoom-out which is not supported"

                    # 2. 计算在当前图像（已裁剪过一次）中的相对位置
                    # 由于都是中心裁剪，起始点计算如下：
                    left_t = (W - crop_w_t) // 2
                    top_t = (H - crop_h_t) // 2
                    
                    # 3. 创建 Mask
                    # 在“不缩放”模式下，mask 逻辑非常直观：直接在当前尺寸下生成矩形 mask
                    mask_resized = np.zeros((H, W), dtype=bool)
                    mask_resized[top_t : top_t + crop_h_t, left_t : left_t + crop_w_t] = True

                    # 4. 应用 Mask (置零超出 tgt_fov 范围的深度)
                    # 这样 tgt_depth 只保留中心更小的 FoV 区域，但图像尺寸和焦距依然保持 infer_fov 的状态
                    tgt_depth = np.where(mask_resized, tgt_depth, 0.0)
                    tgt_depth_mask = tgt_depth_mask & mask_resized
                    # outpaint mask: True means keep region; invert to get fill region
                    outpaint_mask = (~mask_resized).astype(np.uint8) * 255
                tgt_width, tgt_height = W, H  # no resizing, keep original size
                instance['width'] = tgt_width
                instance['height'] = tgt_height

            else:
                raise ValueError(f"Unknown fov_transform_mode: {self.fov_transform_mode}")

            # Recompute target 3D points after any fov/intrinsics/depth modification
            uv_tgt = utils3d.np.uv_map(tgt_height, tgt_width)
            tgt_pts = utils3d.np.unproject_cv(uv_tgt, tgt_depth, intrinsics=tgt_intrinsics)

        # Process segmentation labels
        if self.include_segmentation and segmentation_mask is not None:
            for k in ['undefined', 'unannotated', 'background', 'sky']:
                if k in segmentation_labels:
                    del segmentation_labels[k]
            seg_id2count = dict(zip(*np.unique(tgt_segmentation_mask, return_counts=True)))
            sorted_labels = sorted(segmentation_labels.keys(), key=lambda x: seg_id2count.get(segmentation_labels[x], 0), reverse=True)
            segmentation_labels = {k: segmentation_labels[k] for k in sorted_labels[:self.max_segments] if seg_id2count.get(segmentation_labels[k], 0) >= self.min_seg_area}

        instance.update({
            'image': torch.from_numpy(tgt_image.astype(np.float32) / 255.0).permute(2, 0, 1),
            'image_aux': torch.from_numpy(tgt_image_aux.astype(np.float32) / 255.0).permute(2, 0, 1) if tgt_image_aux is not None else None,
            'depth': torch.from_numpy(tgt_depth).float(),
            'depth_mask': torch.from_numpy(tgt_depth_mask).bool(),
            'intrinsics': torch.from_numpy(tgt_intrinsics).float(),
            'points': torch.from_numpy(tgt_pts).float(),
            'segmentation_mask': torch.from_numpy(tgt_segmentation_mask).long() if tgt_segmentation_mask is not None else None,
            'segmentation_labels': segmentation_labels,
            'is_metric': self.depth_unit is not None,
            'has_sharp_boundary': self.has_sharp_boundary,
            'outpaint_mask': outpaint_mask
        })
        for pose_key in ('extrinsics', 'extrinsic', 'pose', 'camera_pose', 'cam2world', 'world2cam', 'c2w', 'w2c'):
            if pose_key in instance and not isinstance(instance[pose_key], torch.Tensor):
                instance[pose_key] = torch.from_numpy(instance[pose_key]).float()
        
        instance = {k: v for k, v in instance.items() if v is not None}
        
        return instance

    def start(self):
        self.pipeline.start()
    
    def stop(self):
        self.pipeline.stop()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def get(self):
        return self.pipeline.get()
