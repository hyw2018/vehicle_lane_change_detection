import argparse
import os, sys
import shutil
import time
from pathlib import Path
import imageio

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random
import scipy.special
import scipy.spatial.distance  # 用于目标追踪的距离计算
import numpy as np
import torchvision.transforms as transforms
import PIL.Image as image
from collections import defaultdict, deque

from lib.config import cfg
from lib.config import update_config
from lib.utils.utils import create_logger, select_device, time_synchronized
from lib.models import get_net
from lib.dataset import LoadImages, LoadStreams
from lib.core.general import non_max_suppression, scale_coords
from lib.utils import plot_one_box, show_seg_result
from lib.core.function import AverageMeter
from lib.core.postprocess import morphological_process, connect_lane
from tqdm import tqdm

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# ==========================================
# 新增模块 1: 轻量级目标追踪器 (Centroid Tracker)
# ==========================================
class SimpleTracker:
    def __init__(self, max_disappeared=5, max_distance=100):
        self.next_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, rects):
        if len(rects) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return []

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            input_centroids[i] = (int((x1+x2)/2), int((y1+y2)/2))

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.objects[self.next_id] = (input_centroids[i][0], input_centroids[i][1], rects[i])
                self.disappeared[self.next_id] = 0
                self.next_id += 1
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = [(self.objects[o][0], self.objects[o][1]) for o in objectIDs]

            D = scipy.spatial.distance.cdist(np.array(objectCentroids), input_centroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows, usedCols = set(), set()

            for row, col in zip(rows, cols):
                if row in usedRows or col in usedCols: continue
                if D[row, col] > self.max_distance: continue

                objID = objectIDs[row]
                self.objects[objID] = (input_centroids[col][0], input_centroids[col][1], rects[col])
                self.disappeared[objID] = 0
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(D.shape[0])).difference(usedRows)
            unusedCols = set(range(D.shape[1])).difference(usedCols)

            for row in unusedRows:
                objID = objectIDs[row]
                self.disappeared[objID] += 1
                if self.disappeared[objID] > self.max_disappeared:
                    del self.objects[objID]
                    del self.disappeared[objID]

            for col in unusedCols:
                self.objects[self.next_id] = (input_centroids[col][0], input_centroids[col][1], rects[col])
                self.disappeared[self.next_id] = 0
                self.next_id += 1

        active_objects = []
        for obj_id in self.objects:
            if self.disappeared[obj_id] == 0:
                active_objects.append((obj_id, self.objects[obj_id][2]))
        return active_objects

# ==========================================
# 新增模块 2: 辅助计算函数 (光流与车道提取)
# ==========================================
def estimate_ego_motion(prev_gray, curr_gray):
    """计算自车运动引起的全局横向偏移，消除镜头晃动干扰"""
    h, w = prev_gray.shape
    mask = np.zeros_like(prev_gray)
    mask[0:int(h*0.4), :] = 255 # 仅跟踪上半部分天空/建筑背景
    
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    if p0 is None: return 0.0
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, winSize=(15, 15), maxLevel=2)
    good_new, good_old = p1[st == 1], p0[st == 1]
    if len(good_new) == 0: return 0.0
    movement = good_new - good_old
    return np.mean(movement[:, 0])

def get_lane_boundaries(ll_mask):
    """从 YOLOP 输出的车道线 Mask 中提取左右基准坐标"""
    h, w = ll_mask.shape
    eval_y = int(h * 0.75) # 在画面高度 75% 处扫描车道线
    row = ll_mask[eval_y, :]
    pixels = np.where(row > 0)[0]
    
    left_x = np.mean(pixels[pixels < w//2]) if len(pixels[pixels < w//2]) > 0 else w * 0.3
    right_x = np.mean(pixels[pixels >= w//2]) if len(pixels[pixels >= w//2]) > 0 else w * 0.7
    return left_x, right_x

# ==========================================
# 主预测函数
# ==========================================
def detect(cfg, opt):
    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'demo')
    device = select_device(logger, opt.device)
    
    if os.path.exists(opt.save_dir):
        shutil.rmtree(opt.save_dir)
    os.makedirs(opt.save_dir)
    half = device.type != 'cpu'

    # Load model
    model = get_net(cfg)
    checkpoint = torch.load(opt.weights, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    if half:
        model.half()

    # Set Dataloader
    if opt.source.isnumeric():
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size)
        bs = len(dataset)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)
        bs = 1

    names = model.module.names if hasattr(model, 'module') else model.names
    
    t0 = time.time()
    vid_path, vid_writer = None, None
    img = torch.zeros((1, 3, opt.img_size, opt.img_size), device=device)
    _ = model(img.half() if half else img) if device.type != 'cpu' else None
    model.eval()

    inf_time = AverageMeter()
    nms_time = AverageMeter()
    
    # 初始化追踪与意图预测变量
    tracker = SimpleTracker(max_disappeared=5, max_distance=80)
    track_history = defaultdict(lambda: deque(maxlen=20))
    prev_gray = None
    COMPENSATED_DX_THRESHOLD = 5
    FRAME_WINDOW = 15

    for i, (path, img, img_det, vid_cap, shapes) in tqdm(enumerate(dataset), total=len(dataset)):
        
        # 备份原始的 BGR 图像供光流法计算使用
        raw_bgr_frame = img_det.copy()
        
        img = transform(img).to(device)
        img = img.half() if half else img.float()
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
            
        # Inference
        t1 = time_synchronized()
        det_out, da_seg_out, ll_seg_out = model(img)
        t2 = time_synchronized()
        
        inf_out, _ = det_out
        inf_time.update(t2-t1, img.size(0))

        # Apply NMS
        t3 = time_synchronized()
        det_pred = non_max_suppression(inf_out, conf_thres=opt.conf_thres, iou_thres=opt.iou_thres, classes=None, agnostic=False)
        t4 = time_synchronized()
        nms_time.update(t4-t3, img.size(0))
        det = det_pred[0]

        save_path = str(opt.save_dir + '/' + Path(path).name) if dataset.mode != 'stream' else str(opt.save_dir + '/' + "web.mp4")

        # 处理分割掩码
        _, _, height, width = img.shape
        h, w, _ = img_det.shape
        pad_w, pad_h = shapes[1][1]
        pad_w, pad_h = int(pad_w), int(pad_h)
        ratio = shapes[1][0][1]

        da_predict = da_seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        da_seg_mask = torch.nn.functional.interpolate(da_predict, scale_factor=int(1/ratio), mode='bilinear')
        _, da_seg_mask = torch.max(da_seg_mask, 1)
        da_seg_mask = da_seg_mask.int().squeeze().cpu().numpy()
        
        ll_predict = ll_seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        ll_seg_mask = torch.nn.functional.interpolate(ll_predict, scale_factor=int(1/ratio), mode='bilinear')
        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()
        
        # 提取基准车道线坐标 (用于变道判断)
        left_lane_x, right_lane_x = get_lane_boundaries(ll_seg_mask)

        # 渲染背景 (可行驶区域 + 车道线)
        img_det = show_seg_result(img_det, (da_seg_mask, ll_seg_mask), _, _, is_demo=True)

        # 光流法估计自车运动
        curr_gray = cv2.cvtColor(raw_bgr_frame, cv2.COLOR_BGR2GRAY)
        dx_global = estimate_ego_motion(prev_gray, curr_gray) if prev_gray is not None else 0.0
        prev_gray = curr_gray.copy()

        # 处理原生检测框并进行目标追踪
        rects = []
        if len(det):
            # 这行代码极其关键：它保证了坐标映射回原图的绝对正确性！
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img_det.shape).round()
            for *xyxy, conf, cls in reversed(det):
                # 将正确映射后的坐标提取出来喂给追踪器
                rects.append([int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])])

        # 使用手写的追踪算法分配 ID
        tracked_objects = tracker.update(rects)

        # 绘制追踪结果、轨迹和变道意图
        for obj_id, bbox in tracked_objects:
            x1, y1, x2, y2 = bbox
            obj_w, obj_h = x2 - x1, y2 - y1
            center_x, bottom_y = x1 + obj_w/2, y2

            track = track_history[obj_id]
            # 扣除摄像机的全局抖动，保留车辆真实的横向运动
            center_x_comp = center_x - dx_global if len(track) > 0 else center_x
            track.append((center_x_comp, bottom_y))

            intention = "Straight"
            color = (0, 255, 0) # 绿色直行

            # 融合深度学习车道线进行变道判断
            if len(track) >= FRAME_WINDOW:
                true_dx = track[-1][0] - track[-FRAME_WINDOW][0]
                
                # 判断逻辑：有相对横向速度 + 物理中心贴近模型划定的车道线边缘
                if true_dx > COMPENSATED_DX_THRESHOLD and center_x > (right_lane_x - obj_w*0.4):
                    intention = ">> Changing RIGHT"
                    color = (0, 165, 255) # 橙色警告
                elif true_dx < -COMPENSATED_DX_THRESHOLD and center_x < (left_lane_x + obj_w*0.4):
                    intention = "<< Changing LEFT"
                    color = (0, 165, 255)

            # 绘制精准的检测框
            cv2.rectangle(img_det, (x1, y1), (x2, y2), color, 2)
            
            # 绘制带有底色的 ID 和意图标签
            label = f"ID:{obj_id} {intention}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_det, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
            cv2.putText(img_det, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # 绘制车辆平滑的历史轨迹连线
            if len(track) > 2:
                points = np.array(track).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(img_det, [points], isClosed=False, color=color, thickness=2)
        
        # 保存与显示逻辑
        if dataset.mode == 'images':
            cv2.imwrite(save_path, img_det)

        elif dataset.mode == 'video':
            if vid_path != save_path:
                vid_path = save_path
                if isinstance(vid_writer, cv2.VideoWriter):
                    vid_writer.release()
                fourcc = 'mp4v'
                fps = vid_cap.get(cv2.CAP_PROP_FPS)
                img_h, img_w, _ = img_det.shape
                vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*fourcc), fps, (img_w, img_h))
            vid_writer.write(img_det)
        else:
            cv2.imshow('YOLOP ADAS', img_det)
            cv2.waitKey(1)

    print('Results saved to %s' % Path(opt.save_dir))
    print('Done. (%.3fs)' % (time.time() - t0))
    print('inf : (%.4fs/frame)   nms : (%.4fs/frame)' % (inf_time.avg, nms_time.avg))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='weights/End-to-end.pth', help='model.pth path(s)')
    parser.add_argument('--source', type=str, default='inference/videos', help='source')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--save-dir', type=str, default='inference/output', help='directory to save results')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    opt = parser.parse_args()
    with torch.no_grad():
        detect(cfg, opt)