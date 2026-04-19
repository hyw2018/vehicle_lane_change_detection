import argparse
import os, sys
import shutil
import time
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import cv2
import torch
import torch.backends.cudnn as cudnn
import scipy.spatial.distance 
import numpy as np
import torchvision.transforms as transforms
from collections import defaultdict, deque

from lib.config import cfg
from lib.utils.utils import create_logger, select_device, time_synchronized
from lib.models import get_net
from lib.dataset import LoadImages, LoadStreams
from lib.core.general import non_max_suppression, scale_coords
from lib.core.function import AverageMeter
from tqdm import tqdm

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# ==========================================
# 模块 1: 轻量级目标追踪器 (Centroid Tracker)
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
# 模块 2: 自车运动补偿与智能 Ego-Lane 提取
# ==========================================
def estimate_ego_motion(prev_gray, curr_gray):
    h, w = prev_gray.shape
    mask = np.zeros_like(prev_gray)
    mask[0:int(h*0.4), :] = 255 
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=mask, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    if p0 is None: return 0.0
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, winSize=(15, 15), maxLevel=2)
    good_new, good_old = p1[st == 1], p0[st == 1]
    if len(good_new) == 0: return 0.0
    movement = good_new - good_old
    return np.mean(movement[:, 0])

def isolate_ego_lane(ll_mask):
    """提取当前车道，并返回当前车道的掩码、左边界X和右边界X"""
    h, w = ll_mask.shape
    kernel = np.ones((5, 5), np.uint8)
    ll_mask_closed = cv2.morphologyEx(ll_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    num_labels, labels = cv2.connectedComponents(ll_mask_closed)

    components = []
    for lbl in range(1, num_labels):
        y_pts, x_pts = np.where(labels == lbl)
        if len(y_pts) < 30 or len(np.unique(y_pts)) < 2:
            continue
        k, b = np.polyfit(y_pts, x_pts, 1)
        components.append({'label': lbl, 'k': k, 'b': b})

    if not components:
        return np.zeros_like(ll_mask), int(w*0.2), int(w*0.8)

    merged_groups = [] 
    used = set()
    SLOPE_THRESH = 0.5   
    X_DIST_THRESH = w * 0.05  

    for i, c1 in enumerate(components):
        if c1['label'] in used: continue
        current_group = [c1['label']]
        used.add(c1['label'])
        for j, c2 in enumerate(components[i+1:]):
            if c2['label'] in used: continue
            if abs(c1['k'] - c2['k']) < SLOPE_THRESH:
                x1_bottom = c1['k'] * h + c1['b']
                x2_bottom = c2['k'] * h + c2['b']
                x1_mid = c1['k'] * (h/2) + c1['b']
                x2_mid = c2['k'] * (h/2) + c2['b']
                if abs(x1_bottom - x2_bottom) < X_DIST_THRESH and abs(x1_mid - x2_mid) < X_DIST_THRESH:
                    current_group.append(c2['label'])
                    used.add(c2['label'])
        merged_groups.append(current_group)

    y_eval = int(h * 0.8)
    logical_lines = []
    
    for grp in merged_groups:
        grp_y, grp_x = [], []
        for lbl in grp:
            y_p, x_p = np.where(labels == lbl)
            grp_y.extend(y_p)
            grp_x.extend(x_p)
        if len(np.unique(grp_y)) >= 2:
            k, b = np.polyfit(grp_y, grp_x, 1)
            rep_x = k * y_eval + b
            logical_lines.append({'labels': grp, 'rep_x': rep_x})

    logical_lines = sorted(logical_lines, key=lambda item: item['rep_x'])
    ego_labels = []
    left_x_val, right_x_val = int(w*0.2), int(w*0.8)

    if len(logical_lines) >= 2:
        max_dist = -1
        max_pair_idx = -1
        for i in range(len(logical_lines) - 1):
            dist = logical_lines[i+1]['rep_x'] - logical_lines[i]['rep_x']
            if dist > max_dist:
                max_dist = dist
                max_pair_idx = i
        left_line = logical_lines[max_pair_idx]
        right_line = logical_lines[max_pair_idx + 1]
        ego_labels.extend(left_line['labels'])
        ego_labels.extend(right_line['labels'])
        left_x_val = left_line['rep_x']
        right_x_val = right_line['rep_x']
    elif len(logical_lines) == 1:
        line = logical_lines[0]
        ego_labels.extend(line['labels'])
        if line['rep_x'] < w / 2:
            left_x_val = line['rep_x']
            right_x_val = int(w * 0.8)
        else:
            right_x_val = line['rep_x']
            left_x_val = int(w * 0.2)

    ego_mask = np.zeros_like(ll_mask_closed)
    for lbl in ego_labels:
        ego_mask[labels == lbl] = 1

    return ego_mask, left_x_val, right_x_val

# ==========================================
# 主预测逻辑
# ==========================================
def detect(cfg, opt):
    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'demo')
    device = select_device(logger, opt.device)
    
    if os.path.exists(opt.save_dir): shutil.rmtree(opt.save_dir)
    os.makedirs(opt.save_dir)
    half = device.type != 'cpu'

    model = get_net(cfg)
    checkpoint = torch.load(opt.weights, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    if half: model.half()

    if opt.source.isnumeric() or opt.source.endswith('.mp4') or opt.source.endswith('.avi'):
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size) if opt.source.isnumeric() else LoadImages(opt.source, img_size=opt.img_size)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)

    t0 = time.time()
    vid_path, vid_writer = None, None
    img = torch.zeros((1, 3, opt.img_size, opt.img_size), device=device)
    _ = model(img.half() if half else img) if device.type != 'cpu' else None
    model.eval()

    inf_time, nms_time = AverageMeter(), AverageMeter()
    
    tracker = SimpleTracker(max_disappeared=5, max_distance=80)
    track_history = defaultdict(lambda: deque(maxlen=15))
    prev_gray = None
    FRAME_WINDOW = 10 

    for i, (path, img, img_det, vid_cap, shapes) in tqdm(enumerate(dataset), total=len(dataset)):
        raw_bgr_frame = img_det.copy()
        
        img = transform(img).to(device)
        img = img.half() if half else img.float()
        if img.ndimension() == 3: img = img.unsqueeze(0)
            
        t1 = time_synchronized()
        det_out, da_seg_out, ll_seg_out = model(img)
        t2 = time_synchronized()
        inf_out, _ = det_out
        inf_time.update(t2-t1, img.size(0))

        t3 = time_synchronized()
        det_pred = non_max_suppression(inf_out, conf_thres=opt.conf_thres, iou_thres=opt.iou_thres, classes=None, agnostic=False)
        t4 = time_synchronized()
        nms_time.update(t4-t3, img.size(0))
        det = det_pred[0]

        save_path = str(opt.save_dir + '/' + Path(path).name) if dataset.mode != 'stream' else str(opt.save_dir + '/' + "web.mp4")

        _, _, height, width = img.shape
        h, w, _ = img_det.shape
        pad_w, pad_h = int(shapes[1][1][0]), int(shapes[1][1][1])
        
        ll_predict = ll_seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        ll_seg_mask = torch.nn.functional.interpolate(ll_predict, size=(h, w), mode='bilinear')
        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()

        ego_lane_mask, left_lane_x, right_lane_x = isolate_ego_lane(ll_seg_mask)

        # 绘制车道线
        overlay = img_det.copy()
        overlay[ego_lane_mask == 1] = [0, 255, 0] # 绿色车道线
        cv2.addWeighted(overlay, 0.4, img_det, 0.6, 0, img_det)

        curr_gray = cv2.cvtColor(raw_bgr_frame, cv2.COLOR_BGR2GRAY)
        dx_global = estimate_ego_motion(prev_gray, curr_gray) if prev_gray is not None else 0.0
        prev_gray = curr_gray.copy()

        rects = []
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img_det.shape).round()
            for *xyxy, conf, cls in reversed(det):
                rects.append([int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])])

        tracked_objects = tracker.update(rects)

        def get_zone(x_pos):
            margin = w * 0.05 
            if x_pos < left_lane_x + margin: return "LEFT"
            if x_pos > right_lane_x - margin: return "RIGHT"
            return "EGO"

        # ===============================================
        # 核心修改：筛选并找到当前车道内的“第一辆车”
        # ===============================================
        ego_lane_candidates = []

        for obj_id, bbox in tracked_objects:
            x1, y1, x2, y2 = bbox
            obj_w, obj_h = x2 - x1, y2 - y1
            center_x, bottom_y = x1 + obj_w/2, y2

            # 屏蔽远端噪点
            if bottom_y < h * 0.35: continue

            track = track_history[obj_id]
            center_x_comp = center_x - dx_global if len(track) > 0 else center_x
            track.append((center_x_comp, bottom_y))

            if len(track) >= FRAME_WINDOW:
                past_x = track[-FRAME_WINDOW][0]
                curr_x = track[-1][0]
                true_dx = curr_x - past_x
                
                past_zone = get_zone(past_x)
                curr_zone = get_zone(curr_x)

                intention = ""
                color = (0, 255, 0)
                is_in_ego_lane = False

                # 判断意图，只记录与当前车道 (EGO) 发生交互的车辆
                if past_zone == "LEFT" and (curr_zone == "EGO" or true_dx > 8):
                    intention = "Cut-in from LEFT" # 左侧加塞进入
                    color = (0, 0, 255)
                    is_in_ego_lane = True
                elif past_zone == "RIGHT" and (curr_zone == "EGO" or true_dx < -8):
                    intention = "Cut-in from RIGHT" # 右侧加塞进入
                    color = (0, 0, 255)
                    is_in_ego_lane = True
                elif past_zone == "EGO" and (curr_zone == "LEFT" or true_dx < -8):
                    intention = "<< Changing LEFT" # 正在离开本车道(向左)
                    color = (0, 165, 255)
                    is_in_ego_lane = True
                elif past_zone == "EGO" and (curr_zone == "RIGHT" or true_dx > 8):
                    intention = ">> Changing RIGHT" # 正在离开本车道(向右)
                    color = (0, 165, 255)
                    is_in_ego_lane = True
                elif curr_zone == "EGO" and past_zone == "EGO":
                    intention = "Lead Car" # 稳定前车
                    color = (0, 255, 0)
                    is_in_ego_lane = True

                # 如果车辆满足条件，加入候选列表
                if is_in_ego_lane:
                    ego_lane_candidates.append({
                        'id': obj_id,
                        'bbox': bbox,
                        'bottom_y': bottom_y,
                        'intention': intention,
                        'color': color,
                        'track': track
                    })

        # ===============================================
        # 仅仅绘制候选列表中距离最近的那一辆车 (最大 bottom_y)
        # ===============================================
        if len(ego_lane_candidates) > 0:
            # 按底部Y坐标降序排列，取[0]号即为离自车最近的车辆
            ego_lane_candidates.sort(key=lambda item: item['bottom_y'], reverse=True)
            closest_car = ego_lane_candidates[0]

            x1, y1, x2, y2 = closest_car['bbox']
            color = closest_car['color']
            intention = closest_car['intention']
            obj_id = closest_car['id']
            track = closest_car['track']

            # 画框
            cv2.rectangle(img_det, (x1, y1), (x2, y2), color, 3)
            
            # 画文字和底板
            label = f"ID:{obj_id} {intention}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_det, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
            cv2.putText(img_det, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # 画尾迹
            points = np.array(track).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(img_det, [points], isClosed=False, color=color, thickness=2)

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
            cv2.imshow('YOLOP Smart ADAS', img_det)
            cv2.waitKey(1)

    print('Results saved to %s' % Path(opt.save_dir))
    print('Done. (%.3fs)' % (time.time() - t0))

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