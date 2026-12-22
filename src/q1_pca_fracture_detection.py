# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻孔成像展开图裂隙识别完整解决方案
基于数学建模的图像处理方法

数学模型：
1. 预处理：I' = Preprocess(I, N)
2. 特征提取：F = ExtractFeatures(I')
3. 分类决策：M = Classify(F, w, T)
4. 后处理：M' = PostProcess(M)

其中：
- I: 原始图像
- N: 干扰因素集合
- F: 特征向量
- w: 权重向量
- T: 决策阈值
- M': 最终二值化结果
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from scipy import ndimage
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

# Render Chinese labels when a CJK font is available (Windows: Microsoft YaHei / SimHei).
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# ========= 通用“上下边框裁剪 + 回填” =========
import numpy as np
import cv2

def auto_trim_vertical_margins_general(
    img,
    white_thresh=245, black_thresh=10,
    white_frac=0.96, black_frac=0.96,
    flat_std_thresh=4.0,
    min_content_rows=30
):
    """
    仅沿垂直方向裁掉上/下边框，兼容“白边条、黑边条、标尺横条(近纯色)”。
    规则：一行若满足下列任一条件则视为边框行：
      1) 该行 >=white_thresh 的像素比例 >= white_frac  (近白)
      2) 该行 <=black_thresh 的像素比例 >= black_frac  (近黑)
      3) 该行灰度标准差 <= flat_std_thresh             (近纯色/标尺条)
    从上、下各自连续边框行向内收缩；中间至少保留 min_content_rows。
    返回: cropped, meta
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = gray.shape[:2]

    # 行统计
    white_ratio = (gray >= white_thresh).mean(axis=1)
    black_ratio = (gray <= black_thresh).mean(axis=1)
    row_std = gray.std(axis=1)

    # 是否边框行
    is_margin = (white_ratio >= white_frac) | (black_ratio >= black_frac) | (row_std <= flat_std_thresh)

    # 从上往下找首个非边框行
    top = 0
    while top < H and is_margin[top]:
        top += 1

    # 从下往上找首个非边框行
    bottom = H - 1
    while bottom >= 0 and is_margin[bottom]:
        bottom -= 1

    # 极端保护：若有效区太小/整幅误判为边框，则不裁剪
    if bottom - top + 1 < min_content_rows or top >= bottom:
        top, bottom = 0, H - 1

    cropped = img[top:bottom+1, :].copy()
    meta = {"top": top, "bottom_inclusive": bottom, "orig_shape": img.shape}
    return cropped, meta


def restore_vertical_margins(arr_cropped, meta, pad_value=0):
    """
    将裁剪后得到的任意数组(掩码/预处理/分数图)回填到原图大小。
    pad_value: 对掩码用0，对分数图用0.0，对可视化可用原图上下条（自行传入）。
    """
    orig_shape = meta["orig_shape"]
    top = meta["top"]
    bottom_inclusive = meta["bottom_inclusive"]

    arr_full = np.full(orig_shape, pad_value, dtype=arr_cropped.dtype)
    arr_full[top:bottom_inclusive+1, ...] = arr_cropped
    return arr_full


def detect_with_trim_and_restore(detector, img):
    """
    封装：裁剪→检测→把(二值/预处理/分数图)接回原尺寸。
    返回: final_mask_full, processed_full, decision_full, features_cropped
    """
    cropped_img, meta = auto_trim_vertical_margins_general(img)

    # 在“内容区”跑你现有流程
    final_mask_c, processed_c, decision_c, features_c = detector.detect_fractures(cropped_img)

    # 回填成与原图同尺寸
    final_mask_full = restore_vertical_margins(final_mask_c, meta, pad_value=0)
    processed_full  = restore_vertical_margins(processed_c,  meta, pad_value=0)
    decision_full   = restore_vertical_margins(decision_c,   meta, pad_value=0.0)
    return final_mask_full, processed_full, decision_full, features_c

class MathematicalFractureDetector:
    """
    基于数学建模的裂隙检测器
    
    核心数学模型：
    D(x,y) = Σ(w_i * f_i(x,y))
    F(x,y) = 1 if D(x,y) > T, else 0
    """
    
    def __init__(self):
        # 数学模型参数
        self.last_pca_weights = None
        self.last_threshold = None
        self.params = {
            # 预处理参数
            'stitch_kernel_size': (25, 1),      # 拼接线检测核
            'drill_kernel_size': (1, 15),       # 钻头痕迹检测核
            'gaussian_sigma': 1,                # 高斯滤波参数
            
            # 特征提取参数
            'canny_low': 30,                    # Canny低阈值
            'canny_high': 100,                  # Canny高阈值
            'texture_window': 7,                # 纹理分析窗口
            
            # 分类参数
            # 'weights': np.array([0.3, 0.25, 0.2, 0.2, 0.05]),  # 特征权重
            # 随机权重
            # 'weights': self._init_random_weights(7),  # 根据特征数生成随机权重
            'weights': np.array([0.1, 0.25, 0.2, 0.2, 0.03, 0.11,0.11]),  # 根据特征数生成随机权重

            'decision_threshold': 0.22,          # 参考固定阈值（当前流程使用自适应分位阈值）
            'brightness_percentile': 85,        # 亮度阈值百分位
            
            # 后处理参数
            'morphology_kernel_size': 3,        # 形态学核大小
            'min_fracture_area': 50,             # 最小裂隙面积

            # PCA 自动权重参数
            'use_pca_weights': True,  # 启用PCA自动权重（优先级：PCA > 固定权重）
            'pca_max_samples': 500000,  # 抽样上限，避免像素过多
            'pca_random_state': 42,  # 随机种子
            'pca_var_explained': 0.85,  # 累计方差贡献率阈值(选前K个主成分)
            'pca_mode': 'weighted',  # 'pc1' | 'weighted' | 'varshare'（默认推荐'weighted'）


        }
        
        # # 特征名称
        # self.feature_names = [
        #     'intensity', 'gradient_magnitude', 'gradient_direction',
        #     'edges', 'texture_variance'
        # ]

        self.feature_names = [
            'intensity',
            'gradient_magnitude',
            'gradient_direction',
            'edges_deverticalized',  # 用“去竖直”的边缘替换原 edges
            'texture_variance',
            'dark_ridge',  # 新增：黑帽暗脊线
            'dark_center'  # 新增：负拉普拉斯暗中心
        ]

    def _init_random_weights(self, n_features, seed=None):
        """
        生成随机归一化权重向量
        """
        rng = np.random.default_rng(seed)
        w = rng.random(n_features)  # [0,1) 随机数
        w /= w.sum()  # 归一化
        return w

    def preprocess_image(self, image):
        """
        图像预处理数学模型
        
        数学公式：
        I_preprocessed = RemoveStitching(RemoveDrilling(EnhanceContrast(I)))
        
        参数:
            image: 输入图像 I(x,y)
            
        返回:
            processed_image: 预处理后的图像 I'(x,y)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 1. 去除图像拼接线
        gray = self._remove_stitching_lines(gray)
        
        # 2. 去除钻头痕迹
        gray = self._remove_drilling_marks(gray)
        
        # 3. 对比度增强（直方图均衡化）
        gray = cv2.equalizeHist(gray)
        
        return gray
    
    def _remove_stitching_lines(self, image):
        """
        去除图像拼接线
        
        数学模型：
        M_stitch = H_open(I, K_h) > μ_h + 2σ_h
        I_corrected = I - H_open(I, K_h) * M_stitch + Median(I, M_stitch)
        """
        # 水平结构元素 K_h
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.params['stitch_kernel_size'])
        
        # 形态学开运算 H_open(I, K_h)
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # 统计参数计算
        mean_h = np.mean(horizontal_lines)
        std_h = np.std(horizontal_lines)
        
        # 拼接线掩码 M_stitch
        stitching_mask = horizontal_lines > (mean_h + 2 * std_h)
        
        # 图像修复
        result = image.copy()
        result[stitching_mask] = cv2.medianBlur(image, 5)[stitching_mask]
        
        return result
    
    def _remove_drilling_marks(self, image):
        """
        去除钻头痕迹
        
        数学模型：
        M_drill = H_open(I, K_v) > μ_v + σ_v
        I_smoothed = I - H_open(I, K_v) * M_drill + G_σ(I, M_drill)
        """
        # 垂直结构元素 K_v
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.params['drill_kernel_size'])
        
        # 形态学开运算 H_open(I, K_v)
        vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # 统计参数计算
        mean_v = np.mean(vertical_lines)
        std_v = np.std(vertical_lines)
        
        # 钻头痕迹掩码 M_drill
        drilling_mask = vertical_lines > (mean_v + std_v)
        
        # 高斯滤波平滑 G_σ(I, M_drill)
        result = image.copy()
        result[drilling_mask] = cv2.GaussianBlur(image, (1, 7), self.params['gaussian_sigma'])[drilling_mask]
        
        return result
    
    def extract_features(self, image):
        """
        特征提取数学模型
        
        特征向量：F = [f1, f2, f3, f4, f5]
        
        其中：
        f1 = I(x,y)/255                    (强度特征)
        f2 = |∇I(x,y)|                    (梯度幅值)
        f3 = arctan(∂I/∂y / ∂I/∂x)        (梯度方向)
        f4 = Canny(I, Tl, Th)             (边缘特征)
        f5 = σ_local(I, N(x,y))           (纹理特征)
        """
        features = {}
        
        # 1. 强度特征 f1
        features['intensity'] = image.astype(np.float32) / 255.0
        
        # 2. 梯度特征 f2, f3
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        # 梯度幅值 f2
        features['gradient_magnitude'] = np.sqrt(grad_x**2 + grad_y**2)
        # 归一化
        features['gradient_magnitude'] = features['gradient_magnitude'] / np.max(features['gradient_magnitude'])
        
        # 梯度方向 f3
        features['gradient_direction'] = np.arctan2(grad_y, grad_x)
        # 归一化到[0,1]
        features['gradient_direction'] = (features['gradient_direction'] + np.pi) / (2 * np.pi)
        
        # 3. 边缘特征 f4
        edges = cv2.Canny(image, self.params['canny_low'], self.params['canny_high'])
        features['edges'] = (edges > 0).astype(np.float32)
        
        # 4. 纹理特征 f5 (局部方差)
        window_size = self.params['texture_window']
        kernel = np.ones((window_size, window_size), np.float32) / (window_size * window_size)
        
        # 局部均值
        local_mean = cv2.filter2D(image.astype(np.float32), -1, kernel)
        
        # 局部方差
        local_variance = cv2.filter2D((image.astype(np.float32) - local_mean)**2, -1, kernel)
        features['texture_variance'] = np.sqrt(local_variance)
        
        # 归一化纹理特征
        features['texture_variance'] = features['texture_variance'] / np.max(features['texture_variance'])

        # ========= 新增：暗脊线（dark ridge）特征 =========
        # 方案A：黑帽（black-hat）增强暗细线
        bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        black_hat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, bh_kernel).astype(np.float32)
        if black_hat.max() > 1e-6:
            black_hat /= black_hat.max()
        features['dark_ridge'] = black_hat  # 值越大越像“黑色细线”

        # 方案B：拉普拉斯的负响应（暗中心二阶导显著）
        lap = cv2.Laplacian(image, cv2.CV_64F, ksize=3)
        dark_center = np.clip(-lap, 0, None).astype(np.float32)
        if dark_center.max() > 1e-6:
            dark_center /= dark_center.max()
        features['dark_center'] = dark_center

        # ========= 新增：对“严格竖直边”做抑制的边缘特征 =========
        # 竖直条纹通常是泥浆流痕/拼接/钻进痕迹；抑制梯度方向≈0或π（即垂直边界）的响应
        theta = np.arctan2(grad_y, grad_x)  # [-pi, pi]
        vertical_factor = np.abs(np.cos(theta))  # ≈1 表示更“竖直”
        penalty = vertical_factor ** 2  # 指数可调，2或3
        edges_weighted = features['edges'] * (1.0 - penalty)  # 抑制竖直，保留斜/弯
        # 归一到[0,1]
        ew_max = edges_weighted.max()
        features['edges_deverticalized'] = (edges_weighted / ew_max) if ew_max > 1e-6 else edges_weighted

        return features

    def compute_pca_weights(self, features):
        """
        基于 PCA 的三种权重法：
          - 'pc1'      : 只用第1主成分载荷 |a_i1| 归一化
          - 'weighted' : 前K主成分(累计方差≥阈值)，按特征值加权的载荷绝对值
          - 'varshare' : 指标在各主成分的方差贡献(载荷^2) × 主成分方差贡献率

        返回：np.ndarray shape=(len(self.feature_names),)
        """

        # 1) 组装像素-指标矩阵 X: (N, D)
        cols = []
        for name in self.feature_names:
            if name not in features:
                raise ValueError(f"缺少特征: {name}")
            cols.append(features[name].astype(np.float64).ravel())
        X = np.vstack(cols).T  # (N, D)
        D = X.shape[1]
        # print(D)
        # exit()

        # 2) 抽样控制
        max_samples = int(self.params.get('pca_max_samples', 200000))
        rng = np.random.default_rng(self.params.get('pca_random_state', 42))
        if X.shape[0] > max_samples:
            idx = rng.choice(X.shape[0], size=max_samples, replace=False)
            X = X[idx, :]

        # 3) z-score 标准化
        mu = X.mean(axis=0)
        sigma = X.std(axis=0)
        sigma[sigma < 1e-12] = 1.0
        Z = (X - mu) / sigma

        # 4) 协方差矩阵与特征分解
        from sklearn.decomposition import PCA
        pca = PCA(n_components=D)
        pca.fit(Z)
        eigvals = pca.explained_variance_
        eigvecs = pca.components_.T
        # print(eigvals,eigvecs)
        # exit()
        # C = np.cov(Z, rowvar=False)  # (D,D)
        # print(C)
        # exit()
        # eigvals, eigvecs = np.linalg.eigh(C)  # 升序
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]  # 每列是一个主成分的载荷

        # 5) 选取前K个主成分
        total = eigvals.sum() + 1e-12
        cum_ratio = np.cumsum(eigvals) / total
        thr = float(self.params.get('pca_var_explained', 0.85))
        K = int(np.searchsorted(cum_ratio, thr) + 1)
        K = max(1, min(K, D))

        mode = str(self.params.get('pca_mode', 'weighted')).lower()

        # 6) 三种权重计算
        if mode == 'pc1':
            w = np.abs(eigvecs[:, 0])
        elif mode == 'weighted':
            loadings = eigvecs[:, :K]  # (D,K)
            lam = eigvals[:K]  # (K,)
            w = (np.abs(loadings) * lam[None, :]).sum(axis=1)
        elif mode == 'varshare':
            loadings = eigvecs[:, :K]
            lam = eigvals[:K]
            var_ratio = lam / total  # (K,)
            contrib = loadings ** 2  # (D,K)
            w = (contrib * var_ratio[None, :]).sum(axis=1)
        else:
            raise ValueError(f"未知的 pca_mode: {mode}")

        # 7) 归一化
        s = w.sum()
        if s <= 1e-12:
            w = np.ones_like(w) / w.size
        else:
            w = w / s

        # 记录便于调试
        self.last_pca_weights = dict(zip(self.feature_names, w))
        return w

    def auto_threshold_percentile(self, decision_score, q=75):
        return np.percentile(decision_score, q)

    def classify_fractures(self, features, image):
        """
        裂隙分类数学模型
        
        决策函数：
        D(x,y) = Σ(w_i * f_i(x,y))
        
        分类规则：
        F(x,y) = 1 if D(x,y) > T, else 0
        """
        # 获取权重向量
        # weights = self.params['weights']
        # weights = self.compute_pca_weights(features)
        # 获取权重向量：优先用PCA，否则用固定权重
        if self.params.get('use_pca_weights', False):
            weights = self.compute_pca_weights(features)
        else:
            weights = self.params['weights']

        # 计算决策分数
        decision_score = np.zeros_like(image, dtype=np.float32)
        
        # 加权特征融合
        for i, feature_name in enumerate(self.feature_names):
            if feature_name in features:
                decision_score += weights[i] * features[feature_name]
        
        # # 高亮度区域增强
        # brightness_threshold = np.percentile(image, self.params['brightness_percentile'])
        # high_brightness = (image > brightness_threshold).astype(np.float32)
        # # decision_score += 0.1 * high_brightness  # 额外权重
        # 高亮度区域惩罚（抑制白亮伪影）#################
        brightness_threshold = np.percentile(image, self.params['brightness_percentile'])
        high_brightness = (image > brightness_threshold).astype(np.float32)
        decision_score -= 0.15 * high_brightness

        # 二值化分类
        # T = self.auto_threshold_otsu(decision_score)
        # binary_mask = (decision_score > self.params['decision_threshold']).astype(np.uint8)
        threshold = self.auto_threshold_percentile(decision_score)
        self.last_threshold = float(threshold)
        binary_mask = (decision_score > threshold).astype(np.uint8)
        # binary_mask = (decision_score > T).astype(np.uint8)
        return binary_mask, decision_score
    
    def post_process(self, binary_mask):
        """
        后处理数学模型
        
        形态学操作：
        M_open = H_open(M, K_morph)
        M_close = H_close(M_open, K_morph)
        
        连通组件分析：
        M_final = Filter(M_close, area >= A_min)
        """
        # 1. 形态学操作
        kernel_size = self.params['morphology_kernel_size']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # 开运算去除噪声
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        
        # 闭运算连接断裂线条
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        
        # 2. 连通组件分析
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_mask, connectivity=8
        )
        
        # 面积过滤
        min_area = self.params['min_fracture_area']
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                binary_mask[labels == i] = 0
        
        return binary_mask
    
    def detect_fractures(self, image):
        """
        完整的裂隙检测流程
        
        数学模型总结：
        1. 预处理：I' = Preprocess(I, N)
        2. 特征提取：F = ExtractFeatures(I')
        3. 分类决策：M = Classify(F, w, T)
        4. 后处理：M' = PostProcess(M)
        """
        # 1. 预处理
        processed_image = self.preprocess_image(image)
        
        # 2. 特征提取
        features = self.extract_features(processed_image)
        
        # 3. 分类决策
        binary_mask, decision_score = self.classify_fractures(features, processed_image)
        
        # 4. 后处理
        final_mask = self.post_process(binary_mask)
        
        return final_mask, processed_image, decision_score, features
    
    def analyze_results(self, image, binary_mask, decision_score, features):
        """
        结果分析函数
        """
        analysis = {}
        
        # 基本统计
        analysis['fracture_pixels'] = np.sum(binary_mask)
        analysis['total_pixels'] = binary_mask.size
        analysis['fracture_ratio'] = analysis['fracture_pixels'] / analysis['total_pixels']
        
        # 图像统计
        analysis['mean_intensity'] = np.mean(image)
        analysis['std_intensity'] = np.std(image)
        analysis['min_intensity'] = np.min(image)
        analysis['max_intensity'] = np.max(image)
        
        # 决策分数统计
        analysis['mean_decision_score'] = np.mean(decision_score)
        analysis['std_decision_score'] = np.std(decision_score)
        
        # 连通组件分析
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_mask.astype(np.uint8), connectivity=8
        )
        analysis['num_components'] = num_labels - 1
        
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            analysis['max_fracture_area'] = np.max(areas)
            analysis['mean_fracture_area'] = np.mean(areas)
            analysis['min_fracture_area'] = np.min(areas)
        
        return analysis

def create_sample_images():
    """
    创建示例图像数据（基于图像描述）
    """
    images = {}
    
    # 图1-1: 具有V形裂隙和纹理的图像
    img1 = np.random.randint(80, 180, (600, 300), dtype=np.uint8)
    # 添加水平层理
    for y in range(0, 600, 25):
        cv2.line(img1, (0, y), (300, y), np.random.randint(100, 160), 2)
    # 添加V形裂隙
    cv2.line(img1, (100, 200), (150, 300), 255, 4)
    cv2.line(img1, (200, 200), (150, 300), 255, 4)
    # 添加纹理
    for _ in range(50):
        x, y = np.random.randint(0, 300), np.random.randint(0, 600)
        cv2.circle(img1, (x, y), 2, np.random.randint(120, 200), -1)
    images['图1-1'] = img1
    
    # 图1-2: 具有不规则裂隙和泥浆污染的图像
    img2 = np.random.randint(70, 190, (600, 300), dtype=np.uint8)
    # 添加垂直钻头痕迹
    for x in range(0, 300, 8):
        cv2.line(img2, (x, 0), (x, 600), np.random.randint(90, 140), 1)
    # 添加不规则裂隙
    points = [(50, 100), (80, 150), (120, 180), (160, 200), (200, 220)]
    for i in range(len(points)-1):
        cv2.line(img2, points[i], points[i+1], 255, 3)
    # 添加泥浆污染（高亮度区域）
    cv2.circle(img2, (250, 300), 40, 255, -1)
    cv2.circle(img2, (100, 450), 25, 255, -1)
    images['图1-2'] = img2
    
    # 图1-3: 具有复杂裂隙网络的图像
    img3 = np.random.randint(60, 200, (600, 300), dtype=np.uint8)
    # 添加岩石纹理
    for y in range(0, 600, 30):
        cv2.line(img3, (0, y), (300, y), np.random.randint(100, 170), 3)
    # 添加复杂裂隙网络
    fracture_points = [
        [(50, 50), (100, 100), (150, 80), (200, 120)],
        [(80, 200), (120, 250), (180, 280), (220, 300)],
        [(30, 400), (80, 450), (130, 500), (180, 550)]
    ]
    for fracture in fracture_points:
        for i in range(len(fracture)-1):
            cv2.line(img3, fracture[i], fracture[i+1], 255, 2)
    # 添加一些分支裂隙
    cv2.line(img3, (100, 100), (120, 150), 255, 2)
    cv2.line(img3, (150, 80), (170, 130), 255, 2)
    images['图1-3'] = img3
    
    # 添加更多示例图像
    for i in range(4, 11):
        img = np.random.randint(70, 180, (600, 300), dtype=np.uint8)
        # 添加各种特征
        # 水平层理
        for y in range(0, 600, 20):
            cv2.line(img, (0, y), (300, y), np.random.randint(100, 160), 1)
        # 垂直钻头痕迹
        for x in range(0, 300, 6):
            cv2.line(img, (x, 0), (x, 600), np.random.randint(80, 130), 1)
        # 随机裂隙
        for _ in range(np.random.randint(2, 6)):
            start_x = np.random.randint(0, 300)
            start_y = np.random.randint(0, 600)
            end_x = np.random.randint(0, 300)
            end_y = np.random.randint(0, 600)
            cv2.line(img, (start_x, start_y), (end_x, end_y), 255, np.random.randint(2, 5))
        # 泥浆污染
        for _ in range(np.random.randint(1, 4)):
            center_x = np.random.randint(0, 300)
            center_y = np.random.randint(0, 600)
            radius = np.random.randint(15, 35)
            cv2.circle(img, (center_x, center_y), radius, 255, -1)
        
        images[f'图1-{i}'] = img
    
    return images

def create_visualization(image_name, original_image, processed_image, binary_mask, decision_score):
    """
    创建可视化结果
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'图像 {image_name} 裂隙检测数学建模结果', fontsize=16)
    
    # 原始图像
    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title('原始图像 I(x,y)')
    axes[0, 0].axis('off')
    
    # 预处理后图像
    axes[0, 1].imshow(processed_image, cmap='gray')
    axes[0, 1].set_title('预处理后图像 I\'(x,y)')
    axes[0, 1].axis('off')
    
    # 决策分数
    im1 = axes[0, 2].imshow(decision_score, cmap='hot')
    axes[0, 2].set_title('决策分数 D(x,y)')
    axes[0, 2].axis('off')
    plt.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # 二值化结果
    binary_display = 255 - binary_mask * 255
    axes[1, 0].imshow(binary_display, cmap='gray')
    axes[1, 0].set_title('二值化结果 F(x,y)')
    axes[1, 0].axis('off')
    
    # 叠加显示
    overlay = original_image.copy()
    overlay[binary_mask > 0] = 0  # 裂隙区域显示为黑色
    axes[1, 1].imshow(overlay, cmap='gray')
    axes[1, 1].set_title('叠加显示')
    axes[1, 1].axis('off')
    
    # 决策分数直方图
    axes[1, 2].hist(decision_score.flatten(), bins=50, alpha=0.7, color='blue')
    axes[1, 2].axvline(x=np.percentile(decision_score, 75), color='red', linestyle='--', label='决策阈值（75% 分位）')
    axes[1, 2].set_title('决策分数分布')
    axes[1, 2].set_xlabel('决策分数')
    axes[1, 2].set_ylabel('频次')
    axes[1, 2].legend()
    
    plt.tight_layout()
    return fig

def main(input_dir="data/q1", output_dir="results/q1"):
    """
    主函数 - 完整的数学建模流程
    """
    print("="*80)
    print("钻孔成像展开图裂隙识别数学建模解决方案")
    print("="*80)
    
    print("\n数学模型概述:")
    print("1. 预处理: I' = Preprocess(I, N)")
    print("2. 特征提取: F = ExtractFeatures(I')")
    print("3. 分类决策: M = Classify(F, w, T)")
    print("4. 后处理: M' = PostProcess(M)")
    print("\n其中:")
    print("- I: 原始图像")
    print("- N: 干扰因素集合 {岩石纹理, 钻头痕迹, 泥浆污染, 图像拼接线}")
    # print("- F: 特征向量 [强度, 梯度幅值, 梯度方向, 边缘, 纹理]")
    # print("- w: 权重向量 [0.3, 0.25, 0.2, 0.2, 0.05]")
    print("- T: 自适应决策阈值（决策分数的 75% 分位）")
    print("- M': 最终二值化结果")
    
    # 创建示例图像
    print("\n创建示例图像数据...")
    ####################################################################################################
    # image_data = create_sample_images()
    img_list = range(1,11)
    image_data = {}
    for i in img_list:
        img_path = os.path.join(input_dir, f"img_{i}.jpg")
        image_data[f'img_{i}'] = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image_data[f'img_{i}'] is None:
            raise FileNotFoundError(f"Cannot read input image: {img_path}")
    print(f"创建了 {len(image_data)} 个示例图像")
    
    # 初始化检测器
    print("\n初始化数学建模检测器...")
    detector = MathematicalFractureDetector()
    
    # 创建结果目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理所有图像
    results = {}
    print("\n开始数学建模处理...")
    print("-" * 80)
    
    for image_name, image in image_data.items():
        print(f"正在处理: {image_name}")
        
        # 完整的数学建模流程
        # binary_mask, processed_image, decision_score, features = detector.detect_fractures(image)
        binary_mask, processed_image, decision_score, features = detect_with_trim_and_restore(detector, image)

        # 结果分析
        analysis = detector.analyze_results(image, binary_mask, decision_score, features)
        results[image_name] = {
            'original_image': image,
            'processed_image': processed_image,
            'binary_mask': binary_mask,
            'decision_score': decision_score,
            'features': features,
            'analysis': analysis
        }
        
        # 保存二值化结果（裂隙用黑色表示，其他用白色表示）
        binary_result = 255 - binary_mask * 255
        output_path = os.path.join(output_dir, f'result_{image_name}.png')
        cv2.imwrite(output_path, binary_result)
        
        print(f"  检测到裂隙像素: {analysis['fracture_pixels']} ({analysis['fracture_ratio']:.2%})")
        print(f"  决策分数范围: [{np.min(decision_score):.3f}, {np.max(decision_score):.3f}]")
        print(f"  连通组件数: {analysis['num_components']}")
        print(f"  已保存: {output_path}")
    
    # 为重点图像创建可视化
    print("\n创建重点图像可视化...")
    focus_images = ['img_1', 'img_2', 'img_3']
    
    for image_name in focus_images:
        if image_name in results:
            result = results[image_name]
            fig = create_visualization(
                image_name,
                result['original_image'],
                result['processed_image'],
                result['binary_mask'],
                result['decision_score']
            )
            analysis_path = os.path.join(output_dir, f'analysis_{image_name}.png')
            plt.savefig(analysis_path, dpi=65.73, bbox_inches='tight')
            plt.close()
            print(f"已保存分析图表: {analysis_path}")
    
    # 生成数学建模总结报告
    print("\n" + "="*80)
    print("数学建模结果总结")
    print("="*80)
    
    print(f"\n处理图像总数: {len(results)}")
    print(f"数学模型: 基于特征融合的决策函数")
    print(f"特征维度: {len(detector.feature_names)}")
    print(f"权重向量: {detector.params['weights']}")
    print(f"决策阈值（75% 分位）: {detector.last_threshold:.3f}")
    
    print("\n各图像检测结果:")
    print("-" * 80)
    print(f"{'图像名称':<10} {'裂隙像素数':<12} {'总像素数':<12} {'裂隙比例':<10} {'连通组件':<10}")
    print("-" * 80)
    
    for image_name, result in results.items():
        analysis = result['analysis']
        print(f"{image_name:<10} {analysis['fracture_pixels']:<12} {analysis['total_pixels']:<12} {analysis['fracture_ratio']:<10.2%} {analysis['num_components']:<10}")
    
    # 重点分析图1-1, 图1-2, 图1-3
    print("\n" + "="*80)
    print("重点分析图像详细数学建模结果")
    print("="*80)
    
    for image_name in focus_images:
        if image_name in results:
            result = results[image_name]
            analysis = result['analysis']
            
            print(f"\n{image_name} 数学建模详细分析:")
            print(f"  图像尺寸: {result['original_image'].shape}")
            print(f"  检测到的裂隙像素: {analysis['fracture_pixels']}")
            print(f"  裂隙比例: {analysis['fracture_ratio']:.2%}")
            print(f"  平均亮度: {analysis['mean_intensity']:.1f}")
            print(f"  亮度标准差: {analysis['std_intensity']:.1f}")
            print(f"  决策分数均值: {analysis['mean_decision_score']:.3f}")
            print(f"  决策分数标准差: {analysis['std_decision_score']:.3f}")
            print(f"  连通组件数: {analysis['num_components']}")
            
            if analysis['num_components'] > 0:
                print(f"  最大裂隙面积: {analysis['max_fracture_area']} 像素")
                print(f"  平均裂隙面积: {analysis['mean_fracture_area']:.1f} 像素")
                print(f"  最小裂隙面积: {analysis['min_fracture_area']} 像素")
    
    # 数学模型性能分析
    print("\n" + "="*80)
    print("数学模型性能分析")
    print("="*80)
    
    # 计算整体统计
    all_fracture_ratios = [result['analysis']['fracture_ratio'] for result in results.values()]
    all_decision_scores = [np.mean(result['decision_score']) for result in results.values()]
    
    print(f"平均裂隙比例: {np.mean(all_fracture_ratios):.2%}")
    print(f"裂隙比例标准差: {np.std(all_fracture_ratios):.2%}")
    print(f"平均决策分数: {np.mean(all_decision_scores):.3f}")
    print(f"决策分数标准差: {np.std(all_decision_scores):.3f}")
    
    # 特征重要性分析
    print(f"\n特征权重分析:")
    for i, (name, weight) in enumerate(zip(detector.feature_names, detector.params['weights'])):
        print(f"  {name}: {weight:.3f}")
    
    print("\n" + "="*80)
    print("数学建模完成！")
    print("结果文件:")
    print("- results/ 目录: 包含所有图像的二值化检测结果")
    print("- analysis_*.png: 重点图像的数学建模分析图表")
    print("- 裂隙像素用黑色表示，其他像素用白色表示")
    print("="*80)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fracture pixel detection on borehole unwrapped images.")
    parser.add_argument("--input-dir", default="data/q1", help="Directory containing img_1.jpg ... img_10.jpg")
    parser.add_argument("--output-dir", default="results/q1", help="Directory for masks and analysis figures")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)
