import argparse
import os, sys
import shutil
import time
from pathlib import Path
import imageio
import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import random
import numpy as np
import torchvision.transforms as transforms
from collections import defaultdict, deque

# 引入 YOLOv8 用于目标追踪
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from lib.config import cfg
from lib.config import update_config
from lib.utils.utils import create_logger, select_device, time_synchronized
from lib.models import get_net
from lib.dataset import LoadImages, LoadStreams
from lib.core.general import scale_coords
from lib.utils import show_seg_result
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
# 辅助计算函数 (光流与车道提取)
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


def detect(cfg, opt):
    logger, _, _ = create_logger(cfg, cfg.LOG_DIR, 'demo')
    device = select_device(logger, opt.device)
    if os.path.exists(opt.save_dir):
        shutil.rmtree(opt.save_dir)
    os.makedirs(opt.save_dir)
    half = device.type != 'cpu'

    # ---------------------------------------------------------
    # 1. 加载双模型 (YOLOP 负责分割，YOLOv8 负责追踪)
    # ---------------------------------------------------------
    print("正在加载 YOLOP 模型 (可行驶区域与车道线分割)...")
    yolop_model = get_net(cfg)
    checkpoint = torch.load(opt.weights, map_location=device)
    yolop_model.load_state_dict(checkpoint['state_dict'])
    yolop_model = yolop_model.to(device)
    if half: yolop_model.half()
    yolop_model.eval()

    print("正在加载 YOLOv8 模型 (ByteTrack 目标追踪)...")
    tracker_model = YOLO('yolov8n.pt') # 初次运行会自动下载 yolov8n.pt
    
    # ---------------------------------------------------------

    if opt.source.isnumeric() or opt.source.endswith('.mp4') or opt.source.endswith('.avi'):
        cudnn.benchmark = True
        dataset = LoadStreams(opt.source, img_size=opt.img_size) if opt.source.isnumeric() else LoadImages(opt.source, img_size=opt.img_size)
        bs = len(dataset) if opt.source.isnumeric() else 1
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)
        bs = 1

    t0 = time.time()
    vid_path, vid_writer = None, None

    # 初始化意图预测变量
    track_history = defaultdict(lambda: deque(maxlen=20))
    prev_gray = None
    COMPENSATED_DX_THRESHOLD = 5
    FRAME_WINDOW = 15

    for i, (path, img, img_det, vid_cap, shapes) in tqdm(enumerate(dataset), total=len(dataset)):
        
        # 备份原始的 BGR 图像供 YOLOv8 追踪使用
        raw_bgr_frame = img_det.copy()
        
        # --- A. YOLOP 处理流 (处理张量) ---
        img_tensor = transform(img).to(device)
        img_tensor = img_tensor.half() if half else img_tensor.float()
        if img_tensor.ndimension() == 3: img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():
            # 我们丢弃 YOLOP 的检测结果(det_out)，只保留两个分割结果
            _, da_seg_out, ll_seg_out = yolop_model(img_tensor)

        # 处理可行驶区域 Mask
        _, _, height, width = img_tensor.shape
        pad_w, pad_h = int(shapes[1][1][0]), int(shapes[1][1][1])
        ratio = shapes[1][0][1]

        da_predict = da_seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        da_seg_mask = torch.nn.functional.interpolate(da_predict, scale_factor=int(1/ratio), mode='bilinear')
        _, da_seg_mask = torch.max(da_seg_mask, 1)
        da_seg_mask = da_seg_mask.int().squeeze().cpu().numpy()

        # 处理车道线 Mask
        ll_predict = ll_seg_out[:, :, pad_h:(height-pad_h), pad_w:(width-pad_w)]
        ll_seg_mask = torch.nn.functional.interpolate(ll_predict, scale_factor=int(1/ratio), mode='bilinear')
        _, ll_seg_mask = torch.max(ll_seg_mask, 1)
        ll_seg_mask = ll_seg_mask.int().squeeze().cpu().numpy()
        
        # 开启形态学后处理，使车道线更平滑连续
        ll_seg_mask = morphological_process(ll_seg_mask, kernel_size=7, func_type=cv2.MORPH_OPEN)
        ll_seg_mask = connect_lane(ll_seg_mask)

        # 提取基准车道线坐标 (用于变道判断)
        left_lane_x, right_lane_x = get_lane_boundaries(ll_seg_mask)

        # 利用 YOLOP 原生 API 渲染背景 (绿色行驶区 + 红色车道线)
        img_det = show_seg_result(img_det, (da_seg_mask, ll_seg_mask), _, _, is_demo=True)

        # --- B. 运动补偿与光流 ---
        curr_gray = cv2.cvtColor(raw_bgr_frame, cv2.COLOR_BGR2GRAY)
        dx_global = estimate_ego_motion(prev_gray, curr_gray) if prev_gray is not None else 0.0
        prev_gray = curr_gray.copy()

        # --- C. YOLOv8 ByteTrack 处理流 ---
        # 对原始画面进行追踪，仅保留车辆(2=car, 5=bus, 7=truck)
        track_results = tracker_model.track(raw_bgr_frame, persist=True, classes=[2, 5, 7], conf=opt.conf_thres, verbose=False)

        # 确保当前帧检测到了目标
        if len(track_results) > 0 and len(track_results[0].boxes) > 0:
            # 【核心修复】直接提取绝对坐标 xyxy (左上角x, 左上角y, 右下角x, 右下角y)，避免手动转换产生偏移
            boxes = track_results[0].boxes.xyxy.cpu().numpy()
            
            # ByteTrack 追踪器在极少数情况下可能还没为目标分配 ID
            if track_results[0].boxes.id is not None:
                track_ids = track_results[0].boxes.id.int().cpu().tolist()
            else:
                track_ids = [-1] * len(boxes) # 如果没分配ID，临时设为 -1

            for box, track_id in zip(boxes, track_ids):
                # 直接获取精准的边界坐标
                x1, y1, x2, y2 = map(int, box)
                w, h = x2 - x1, y2 - y1
                center_x, bottom_y = x1 + w/2, y2
                
                intention = "Straight"
                color = (0, 255, 0) # 绿色代表直行

                # 仅对有效分配了 ID 的车辆进行轨迹记录和变道预测
                if track_id != -1:
                    track = track_history[track_id]
                    # 扣除全局抖动
                    center_x_comp = center_x - dx_global if len(track) > 0 else center_x
                    track.append((center_x_comp, bottom_y))

                    # 判断变道意图
                    if len(track) >= FRAME_WINDOW:
                        true_dx = track[-1][0] - track[-FRAME_WINDOW][0]
                        
                        if true_dx > COMPENSATED_DX_THRESHOLD and center_x > (right_lane_x - w*0.4):
                            intention = ">> Changing RIGHT"
                            color = (0, 165, 255) # 橙色警告
                        elif true_dx < -COMPENSATED_DX_THRESHOLD and center_x < (left_lane_x + w*0.4):
                            intention = "<< Changing LEFT"
                            color = (0, 165, 255)

                # 绘制精准的检测框
                cv2.rectangle(img_det, (x1, y1), (x2, y2), color, 2)
                
                # 绘制标签
                display_id = track_id if track_id != -1 else "Detect"
                label = f"ID:{display_id} {intention}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img_det, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
                cv2.putText(img_det, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # 绘制历史轨迹连线
                if track_id != -1 and len(track) > 2:
                    points = np.array(track).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img_det, [points], isClosed=False, color=color, thickness=2)

        # ---------------------------------------------------------
        # 保存与显示逻辑
        # ---------------------------------------------------------
        save_path = str(opt.save_dir + '/' + Path(path).name) if dataset.mode != 'stream' else str(opt.save_dir + '/' + "web.mp4")
        
        # 后台保存逻辑 (图片或视频)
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

        # ==========================================
        # 新增：无论什么模式，强制实时弹出窗口显示每一帧
        # ==========================================
        # 缩小显示窗口尺寸，防止原视频分辨率过大超出屏幕
        # cv2.namedWindow('YOLOP + YOLOv8 Tracker', cv2.WINDOW_NORMAL) 
        # cv2.resizeWindow('YOLOP + YOLOv8 Tracker', 1280, 720)
        
        cv2.imshow('YOLOP + YOLOv8 Tracker', img_det)
        
        # 等待 1 毫秒并检测键盘输入，如果按下 'q' 键则提前结束处理
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[提示] 用户按下了 'q' 键，视频处理已提前终止。")
            break

    # ====== for 循环结束后的清理工作 (别忘了替换这部分) ======
    if isinstance(vid_writer, cv2.VideoWriter):
        vid_writer.release()
    cv2.destroyAllWindows() # 关闭所有弹出的显示窗口
    
    print('Results saved to %s' % Path(opt.save_dir))
    print('Done. (%.3fs)' % (time.time() - t0))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='weights/End-to-end.pth', help='model.pth path(s)')
    parser.add_argument('--source', type=str, default='inference/videos', help='source')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    # 默认使用 GPU 加速双模型推理
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--save-dir', type=str, default='inference/output', help='directory to save results')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    opt = parser.parse_args()
    
    with torch.no_grad():
        detect(cfg, opt)