import numpy as np
import cv2
from pywt import dwt2, idwt2
import os
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.signal import find_peaks
import concurrent.futures
import multiprocessing
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func



# 静态辅助函数
# ==========================================
def cv_imread(file_path):
    cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv_img

def cv_imwrite(path, img):
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = np.clip(img, 0, 255).astype(np.uint8)
    suffix = os.path.splitext(path)[-1] or '.png'
    if not suffix: path += suffix
    try:
        folder = os.path.dirname(path)
        if folder and not os.path.exists(folder): os.makedirs(folder)
        is_success, buffer = cv2.imencode(suffix, img)
        if is_success: buffer.tofile(path)
    except Exception as e: print(f"保存出错: {e}")




# 并行 Worker 函数 (逻辑严格对应 block_add_wm)
# ==========================================
def _worker_embed_block(args):
    """
    args: (block, index_permutation, wm_bit, mask_block, mod, alpha, center_alpha)
    对应原代码: block_add_wm 函数
    """
    block_in, idx_perm, wm_bit, mask_val, mod, alpha, center_alpha = args
    
    # 1. 检查 Ignore Mask (原代码逻辑)
    # if np.mean(local_mask) > 0.5: return block
    if mask_val is not None:
        if np.mean(mask_val) > 0.5:
            return block_in # 原样返回

    # 2. Shift to Center (原代码逻辑)
    # target_center = 128 + self.center_alpha * (block.mean() - 128)
    # block = (block - target_center) * self.alpha + target_center
    block = block_in.astype(np.float32)
    target_center = 128 + center_alpha * (np.mean(block) - 128)
    block = (block - target_center) * alpha + target_center

    # 3. DFT (原代码逻辑)
    # dft = cv2.dft(block.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft = cv2.dft(block, flags=cv2.DFT_COMPLEX_OUTPUT)
    
    # 4. 获取指定位置的幅度 (原代码使用了 shuffle 后的 index)
    # 原代码逻辑比较隐晦：它 shuffle 了一个 index 数组 (0..15)，但在 block_add_wm 里并没有用到这个 index 参数来选频段！
    # ！！！重点检查原代码 block_add_wm ！！！
    # 原代码：
    # dft = cv2.dft(...)
    # mag = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
    # current_mag = mag[0, 0]  <-- 始终取的是 DC 分量 (0,0)
    # 
    # 结论：原代码传入了 index 但根本没用它来改变嵌入位置，始终嵌在 [0,0]。
    # 但是！random_dct.shuffle(index) 会消耗随机种子的状态。
    # 为了保持一致性，我们必须保留随机种子的消耗过程，但在 Worker 里其实不需要 index。
    
    mag = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
    current_mag = mag[0, 0]

    # 5. 量化调制 (原代码逻辑)
    # target_mag = ... if wm_1 >= 128 else ...
    if wm_bit >= 128:
        target_mag = current_mag - current_mag % mod + 0.75 * mod
    else:
        target_mag = current_mag - current_mag % mod + 0.25 * mod

    if current_mag > 1e-6:
        scale = target_mag / current_mag
        dft[0, 0, 0] *= scale
        dft[0, 0, 1] *= scale
    else:
        dft[0, 0, 0] = target_mag
        dft[0, 0, 1] = 0

    # 6. IDFT
    block_back = cv2.idft(dft, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    return block_back



# 类：基于排序的局部亮度重组器 (完全恢复原逻辑)
# ==========================================
class BrightnessRankQuantizer:
    def __init__(self, n_levels=4, block_shape=(4,4), context_blocks=13):
        if context_blocks % 2 == 0: context_blocks += 1
        self.n_levels = n_levels
        self.block_shape = block_shape
        self.context_blocks = context_blocks 
        self.global_levels = None 

    def fit(self, img, ignore_mask=None):
        """
        Fit: 寻找白色区域的层级，但强制加入 0 作为黑色基准。
        """
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        else:
            gray = img.astype(np.uint8)

        # 1. 提取有效像素
        if ignore_mask is not None:
            if ignore_mask.shape != gray.shape:
                mask_resized = cv2.resize(ignore_mask.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
                valid_pixels = gray[~mask_resized]
            else:
                valid_pixels = gray[~ignore_mask]
        else:
            valid_pixels = gray.flatten()

        if len(valid_pixels) < 100: valid_pixels = gray.flatten()

        # 2. 计算直方图
        hist, bins = np.histogram(valid_pixels, bins=256, range=[0, 256])
        
        # 3. 寻找白色波峰
        temp_hist = hist.copy()
        temp_hist[:50] = 0 # 忽略暗部
        temp_hist[255] = 0 
        
        peaks, _ = find_peaks(temp_hist, height=np.max(temp_hist)*0.1, distance=20)
        
        candidates = list(peaks)
        candidates.append(255) # 强制加最亮白
        
        sorted_candidates = sorted(list(set(candidates)))
        
        # 取最亮的 n_levels 个作为白色基准
        if len(sorted_candidates) < self.n_levels:
            min_p = sorted_candidates[0] if len(sorted_candidates) > 0 else 128
            white_levels = np.linspace(min_p, 255, self.n_levels)
        else:
            white_levels = np.array(sorted_candidates[-self.n_levels:])
            
        self.global_levels = np.concatenate(([0], white_levels)).astype(int)
        print(f"【Fit 结果】基准层级 (含黑): {self.global_levels}")

    @staticmethod
    def _worker_apply_strip(args):
        """
        并行 Worker：处理图像的一个水平切片 (Strip)
        """
        # 解包参数
        (padded_img, start_r, end_r, new_w, block_shape, context_blocks, global_levels) = args
        
        bh, bw = block_shape
        pad_b_count = context_blocks // 2 
        pad_h = pad_b_count * bh
        pad_w = pad_b_count * bw
        
        ctx_pixel_h = context_blocks * bh
        ctx_pixel_w = context_blocks * bw
        PIXEL_THRESH = 100
        
        # 计算该切片的高度
        h_strip = end_r - start_r
        
        # 初始化结果容器
        # 注意：这里的 processed_strip 是对应原图(new_h, new_w)中的一部分
        processed_strip = np.zeros((h_strip, new_w), dtype=np.float32)
        
        # 预先切片 global_levels 以加速向量化计算
        # global_levels[0] 是黑色基准(0)，我们在高反差映射时主要关心白阶
        real_levels = global_levels[1:]
        
        # 遍历该切片内的所有 Block
        # r 是相对于原图有效区域的行坐标
        for r in range(start_r, end_r, bh):
            # 计算当前行在 strip 结果中的相对索引
            strip_row_idx = r - start_r
            
            for c in range(0, new_w, bw):
                # 获取上下文 (Context)
                # 注意：padded_img 已经包含了 padding，所以直接取切片
                # 原图坐标 (r, c) 对应 padded_img 中的 (r, c) 是左上角
                # context_roi 是从 (r, c) 开始截取 ctx_pixel_h x ctx_pixel_w
                # 因为 padded_img 是 copyMakeBorder 生成的，(0,0)其实就是 ROI 的左上角
                context_roi = padded_img[r : r + ctx_pixel_h, c : c + ctx_pixel_w]
                
                # 获取中心块 (Center Block)
                center_block = context_roi[pad_h : pad_h + bh, pad_w : pad_w + bw]
                
                # 统计
                ctx_min, ctx_max = np.percentile(context_roi, [0, 100])
                
                # 亮度掩膜
                brightness_mask = center_block >= PIXEL_THRESH
                
                # 准备输出块
                # 为了保持精度和防止修改原引用，显式拷贝
                quantized_block = center_block.copy().astype(np.float32)
                
                if not np.any(brightness_mask):
                    processed_strip[strip_row_idx:strip_row_idx+bh, c:c+bw] = quantized_block
                    continue
                
                if (ctx_max - ctx_min) < 10:
                    # 低反差区域：整体吸附
                    mean_val = np.mean(center_block)
                    idx = (np.abs(global_levels - mean_val)).argmin()
                    target = global_levels[idx]
                    quantized_block[brightness_mask] = target
                else:
                    # 高反差区域：拉伸 + 逐像素量化
                    norm_block = (center_block - ctx_min) / (ctx_max - ctx_min + 1e-5)
                    norm_block = np.clip(norm_block, 0.0, 1.0)
                    mapped_block = norm_block * 255.0
                    
                    # === 向量化加速 (替换原有的双层循环) ===
                    # 计算每个像素与所有 real_levels 的距离
                    # mapped_block: (bh, bw) -> (bh, bw, 1)
                    # real_levels: (levels-1,) -> (1, 1, levels-1)
                    # dist: (bh, bw, levels-1)
                    dist = np.abs(mapped_block[..., None] - real_levels[None, None, :])
                    
                    # 找到最小距离的索引
                    min_indices = np.argmin(dist, axis=2) # (bh, bw)
                    
                    # 映射回数值 (注意 indices 对应 real_levels，所以是 global_levels[1:])
                    matched_vals = real_levels[min_indices]
                    
                    # 应用 Mask
                    quantized_block[brightness_mask] = matched_vals[brightness_mask]

                # 填入结果 Strip
                processed_strip[strip_row_idx:strip_row_idx+bh, c:c+bw] = quantized_block
                
        return processed_strip

    def apply(self, img, ignore_mask=None):
        if self.global_levels is None: self.fit(img, ignore_mask)
            
        h, w = img.shape[:2]
        bh, bw = self.block_shape
        new_h = h - (h % bh)
        new_w = w - (w % bw)
        
        # 1. 预处理图像 (灰度化)
        if len(img.shape) == 3:
            src = img[:new_h, :new_w]
            gray = cv2.cvtColor(src.astype(np.uint8), cv2.COLOR_BGR2GRAY) if src.shape[2]==3 else src
        else:
            gray = img[:new_h, :new_w]

        # 2. 制作 Padding 图 (Context)
        pad_b_count = self.context_blocks // 2 
        pad_h = pad_b_count * bh
        pad_w = pad_b_count * bw
        padded_img = cv2.copyMakeBorder(gray, pad_h, pad_h, pad_w, pad_w, value=10, borderType=cv2.BORDER_CONSTANT)
        
        # 3. 准备并行任务
        # 根据 CPU 核心数切分任务
        num_cores = min(multiprocessing.cpu_count(), 8)
        chunk_h = (new_h // bh // num_cores) * bh # 确保切分高度是 bh 的整数倍
        if chunk_h == 0: chunk_h = bh # 防止图片太小
        
        tasks = []
        for r_start in range(0, new_h, chunk_h):
            r_end = min(r_start + chunk_h, new_h)
            # 打包参数
            # 注意：传入整个 padded_img。在 Windows (spawn) 模式下会有拷贝开销，但在 Linux (fork) 下是高效的。
            # 考虑到图片本身不大 (几M)，即使是 Windows 拷贝也比 Python 单核循环快得多。
            task_args = (padded_img, r_start, r_end, new_w, self.block_shape, self.context_blocks, self.global_levels)
            tasks.append(task_args)
            
        print(f"   >>> 启动光照重组并行处理 (Tasks: {len(tasks)})...")
        
        processed_img = np.zeros((new_h, new_w), dtype=np.float32)
        
        # 4. 执行并行计算
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
            # 这里的 map 会保持顺序返回结果
            results = list(executor.map(self._worker_apply_strip, tasks))
            
        # 5. 拼装结果
        curr_r = 0
        for res_strip in results:
            h_strip = res_strip.shape[0]
            processed_img[curr_r : curr_r + h_strip, :] = res_strip
            curr_r += h_strip
            
        return processed_img



# 主水印类
# ==========================================
class watermark():
    def __init__(self, random_seed_wm, random_seed_dct, mod, mod2=None, wm_shape=None, block_shape=(4,4), color_mod='YUV', dwt_deep=1, alpha=0.9, center_alpha=0.8, is_smooth=True):
        self.block_shape = block_shape 
        self.random_seed_wm = random_seed_wm
        self.random_seed_dct = random_seed_dct
        self.mod = mod
        self.mod2 = mod2
        self.wm_shape = wm_shape
        self.color_mod = color_mod
        self.dwt_deep = dwt_deep
        self.alpha = alpha
        self.center_alpha = center_alpha
        self.is_smooth = is_smooth
        self.smooth_deep = 1
        
        self.rank_quantizer = BrightnessRankQuantizer(n_levels=3, block_shape=block_shape)
        self.ignore_mask = None 

    def init_block_add_index(self, img_shape):
        """
        【重要】完全恢复原版逻辑
        """
        shape0_int, shape1_int = int(img_shape[0]/self.block_shape[0]), int(img_shape[1]/self.block_shape[1])
        if not shape0_int*shape1_int >= self.wm_shape[0]*self.wm_shape[1]:
            print("水印的大小超过图片的容量")
        self.part_shape = (shape0_int*self.block_shape[0], shape1_int*(self.block_shape[1]))
        
        # 原代码逻辑：meshgrid(arange(rows), arange(cols))
        # 这会产生特殊的遍历顺序，必须保留！
        self.block_add_index0, self.block_add_index1 = np.meshgrid(np.arange(shape0_int), np.arange(shape1_int))
        self.block_add_index0, self.block_add_index1 = self.block_add_index0.flatten(), self.block_add_index1.flatten()
        
        self.length = self.block_add_index0.size
        
    def convolution_smooth(self, img, kernel_size=5):
        if img is None: return None
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        smoothed_img = img
        for _ in range(self.smooth_deep):
            smoothed_img = cv2.filter2D(smoothed_img, -1, kernel)
        return smoothed_img
        
    def generate_ignore_mask(self, img):
        _, mask = cv2.threshold(img.astype(np.uint8), 100, 255, cv2.THRESH_BINARY_INV)
        factor = 2 ** self.dwt_deep
        h, w = mask.shape
        small_h = h // factor
        small_w = w // factor
        mask_resized = cv2.resize(mask, (small_w, small_h), interpolation=cv2.INTER_AREA)
        self.ignore_mask = mask_resized > 127

    def read_ori_img(self, filename):
        ori_img = cv_imread(filename).astype(np.float32)
        if self.is_smooth:
            ori_img = self.convolution_smooth(ori_img)
        self.ori_img_shape = ori_img.shape[:2]
        
        if self.color_mod == 'RGB':
            self.ori_img_YUV = ori_img
        elif self.color_mod == 'YUV':
            self.ori_img_YUV = cv2.cvtColor(ori_img, cv2.COLOR_BGR2YUV)

        self.generate_ignore_mask(self.ori_img_YUV[:,:,0])

        if not self.ori_img_YUV.shape[0]%(2**self.dwt_deep)==0:
            temp = (2**self.dwt_deep)-self.ori_img_YUV.shape[0]%(2**self.dwt_deep)
            self.ori_img_YUV = np.concatenate((self.ori_img_YUV,np.zeros((temp,self.ori_img_YUV.shape[1],3))),axis=0)
        if not self.ori_img_YUV.shape[1]%(2**self.dwt_deep)==0:
            temp = (2**self.dwt_deep)-self.ori_img_YUV.shape[1]%(2**self.dwt_deep)
            self.ori_img_YUV = np.concatenate((self.ori_img_YUV,np.zeros((self.ori_img_YUV.shape[0],temp,3))),axis=1)

        def get_dwt(data):
            coeffs = dwt2(data, 'haar')
            ll = coeffs[0]
            coeffs_list = [coeffs[1]]
            for i in range(self.dwt_deep-1):
                coeffs = dwt2(ll, 'haar')
                ll = coeffs[0]
                coeffs_list.append(coeffs[1])
            return ll, coeffs_list

        self.ha_Y, self.coeffs_Y = get_dwt(self.ori_img_YUV[:,:,0])
        self.ha_U, self.coeffs_U = get_dwt(self.ori_img_YUV[:,:,1])
        self.ha_V, self.coeffs_V = get_dwt(self.ori_img_YUV[:,:,2])
        
        self.ha_block_shape = (int(self.ha_Y.shape[0]/self.block_shape[0]),int(self.ha_Y.shape[1]/self.block_shape[1]),self.block_shape[0],self.block_shape[1])
        strides = self.ha_Y.itemsize*(np.array([self.ha_Y.shape[1]*self.block_shape[0],self.block_shape[1],self.ha_Y.shape[1],1]))
        
        # 使用的是 ha_Y_block
        self.ha_Y_block = np.lib.stride_tricks.as_strided(self.ha_Y.copy(),self.ha_block_shape,strides)
        self.ha_U_block = np.lib.stride_tricks.as_strided(self.ha_U.copy(),self.ha_block_shape,strides)
        self.ha_V_block = np.lib.stride_tricks.as_strided(self.ha_V.copy(),self.ha_block_shape,strides)

    def read_wm(self, filename):
        self.wm = cv_imread(filename)[:,:,0]
        self.wm_shape = self.wm.shape[:2]
        # 必须先调用 read_ori_img 初始化 ha_Y 才能调用这个，原代码逻辑如此
        self.init_block_add_index(self.ha_Y.shape) 
        self.wm_flatten = self.wm.flatten()
        if self.random_seed_wm:
            self.random_wm = np.random.RandomState(self.random_seed_wm)
            self.random_wm.shuffle(self.wm_flatten)

    def block_add_wm(self, block, index, i):
        # 【关键】检查是否在忽略名单中
        # 获取当前 Block 在 LL 层中的坐标
        r_idx = self.block_add_index0[i]
        c_idx = self.block_add_index1[i]
        
        # 获取对应位置的 Mask
        # self.ignore_mask 已经是 DWT LL 层分辨率
        # 但它是像素级的，我们需要看这个 Block 覆盖的区域
        # 实际上 block_add_index0/1 是 Block 的索引
        # 对应 mask 中的坐标应该是 r_idx * block_h : (r_idx+1)*block_h
        bh, bw = self.block_shape
        r_start = r_idx * bh
        c_start = c_idx * bw
        
        # 注意边界检查 (Padding后的尺寸可能比 mask 大一点点，mask 需要 padding 或 resize)
        # 这里为了稳健，如果越界就默认为 False
        if r_start < self.ignore_mask.shape[0] and c_start < self.ignore_mask.shape[1]:
            local_mask = self.ignore_mask[r_start:r_start+bh, c_start:c_start+bw]
            # 如果 Block 内黑色像素占比超过一半，则跳过
            if np.mean(local_mask) > 0.5:
                return block # 原样返回，不嵌入
        
        # 1. 安全预处理 (Shift to Center)
        target_center = 128 + self.center_alpha * (block.mean() - 128)
        block = (block - target_center) * self.alpha + target_center
        
        # 2. 准备嵌入数据
        i = i % (self.wm_shape[0] * self.wm_shape[1])
        wm_1 = self.wm_flatten[i]

        # 3. DFT 变换
        dft = cv2.dft(block.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
        mag = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
        current_mag = mag[0, 0]
        
        # 5. 量化调制
        target_mag = (current_mag - current_mag % self.mod + 3/4 * self.mod) if wm_1 >= 128 else (current_mag - current_mag % self.mod + 1/4 * self.mod)
        
        if current_mag > 1e-6:
            scale = target_mag / current_mag
            dft[0, 0, 0] *= scale
            dft[0, 0, 1] *= scale
        else:
            dft[0, 0, 0] = target_mag
            dft[0, 0, 1] = 0

        block_back = cv2.idft(dft, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        return block_back

    def embed(self, filename, ori_path=None):
        embed_ha_Y_block=self.ha_Y_block.copy()
        
        self.random_dct = np.random.RandomState(self.random_seed_dct)
        index = np.arange(self.block_shape[0]*self.block_shape[1])

        for i in range(self.length):
            self.random_dct.shuffle(index)
            embed_ha_Y_block[self.block_add_index0[i],self.block_add_index1[i]] = self.block_add_wm(embed_ha_Y_block[self.block_add_index0[i],self.block_add_index1[i]],index,i)

        embed_ha_Y_part = np.concatenate(embed_ha_Y_block,1)
        embed_ha_Y_part = np.concatenate(embed_ha_Y_part,1)
        embed_ha_Y = self.ha_Y.copy()
        embed_ha_Y[:self.part_shape[0],:self.part_shape[1]] = embed_ha_Y_part

        # IDWT
        def idwt_channel(ha, coeffs_list):
            res = ha
            for i in range(len(coeffs_list)):
                res = idwt2((res, coeffs_list[-(i+1)]), 'haar')
            return res

        embed_img_Y = idwt_channel(embed_ha_Y, self.coeffs_Y)
        temp_U = idwt_channel(self.ha_U, self.coeffs_U)
        temp_V = idwt_channel(self.ha_V, self.coeffs_V)
        
        embed_img_YUV = np.zeros((embed_img_Y.shape[0], embed_img_Y.shape[1], 3), dtype=np.float32)
        embed_img_YUV[:,:,0] = embed_img_Y
        embed_img_YUV[:,:,1] = temp_U
        embed_img_YUV[:,:,2] = temp_V

        embed_img_YUV=embed_img_YUV[:self.ori_img_shape[0],:self.ori_img_shape[1]]
        
        if self.color_mod == 'RGB':
            embed_img = embed_img_YUV
        elif self.color_mod == 'YUV':
            embed_img = cv2.cvtColor(embed_img_YUV,cv2.COLOR_YUV2BGR)

        embed_img[embed_img>255]=255
        embed_img[embed_img<0]=0

        # Fit 量化器 (只对有效白色区域)
        # 注意：这里我们传入 self.ignore_mask，这要求 mask 尺寸与 embed_img 匹配
        # 但 self.ignore_mask 是 DWT LL 尺寸。
        # 所以 Fit 时最好重新生成原图尺寸的 mask，或者在 fit 内部处理缩放
        # 为了简单，我们在 fit 内部会检查，如果需要 resize 会自动做
        # 传入原始尺寸的 Y 通道给 fit
        y_channel = embed_img_YUV[:,:,0]
        # 需要把 DWT 尺寸的 mask 放大回去
        mask_full = cv2.resize(self.ignore_mask.astype(np.uint8), (y_channel.shape[1], y_channel.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        
        self.rank_quantizer.fit(y_channel, ignore_mask=mask_full)

        cv_imwrite(filename, embed_img)

        # test ncc
        if ori_path:
            print("【评价】图像保真度 NCC (原图 vs 加水印图): ")
            self.test_ncc(ori_path, filename)

        print("嵌入完成了！！")

    def block_get_wm(self, block, index):
        # 严格对应 block_get_wm
        dft = cv2.dft(block.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
        mag = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
        max_s = mag[0, 0]
        wm_1 = 255 if max_s % self.mod > self.mod / 2 else 0
        return wm_1

    def extract(self, filename, out_wm_name, debug_path="rank_reconstruct_debug.png", is_real=False, ori_wm_path=None):
        print(">>> 正在提取水印...")
        if not self.wm_shape:
            print("水印的形状未设定")
            return 0
        
        embed_img = cv_imread(filename).astype(np.float32)
        if self.color_mod == 'RGB':
            embed_img_YUV = embed_img
        elif self.color_mod == 'YUV':
            embed_img_YUV = cv2.cvtColor(embed_img, cv2.COLOR_BGR2YUV)

        if not embed_img_YUV.shape[0]%(2**self.dwt_deep)==0:
            temp = (2**self.dwt_deep)-embed_img_YUV.shape[0]%(2**self.dwt_deep)
            embed_img_YUV = np.concatenate((embed_img_YUV,np.zeros((temp,embed_img_YUV.shape[1],3))),axis=0)
        if not embed_img_YUV.shape[1]%(2**self.dwt_deep)==0:
            temp = (2**self.dwt_deep)-embed_img_YUV.shape[1]%(2**self.dwt_deep)
            embed_img_YUV = np.concatenate((embed_img_YUV,np.zeros((embed_img_YUV.shape[0],temp,3))),axis=1)
        
        embed_img_Y = embed_img_YUV[:,:,0].astype(np.float32)
        
        self.generate_ignore_mask(embed_img_Y)
        
        if is_real:
            print(">>> 正在进行 Block 级光照重构与像素重组...")
            mask_full = cv2.resize(self.ignore_mask.astype(np.uint8), (embed_img_Y.shape[1], embed_img_Y.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            clean_Y = self.rank_quantizer.apply(embed_img_Y, ignore_mask=mask_full)
            cv_imwrite(debug_path, clean_Y)
            embed_img_Y = clean_Y
        
        coeffs_Y = dwt2(embed_img_Y,'haar')
        ha_Y = coeffs_Y[0]
        for i in range(self.dwt_deep-1):
            coeffs_Y = dwt2(ha_Y,'haar')
            ha_Y = coeffs_Y[0]

        self.init_block_add_index(ha_Y.shape)
        
        ha_block_shape = (int(ha_Y.shape[0]/self.block_shape[0]),int(ha_Y.shape[1]/self.block_shape[1]),self.block_shape[0],self.block_shape[1])
        strides = ha_Y.itemsize*(np.array([ha_Y.shape[1]*self.block_shape[0],self.block_shape[1],ha_Y.shape[1],1]))
        ha_Y_block = np.lib.stride_tricks.as_strided(ha_Y.copy(),ha_block_shape,strides)

        self.wm_votes = defaultdict(list)
        self.random_dct = np.random.RandomState(self.random_seed_dct)
        index = np.arange(self.block_shape[0]*self.block_shape[1])
        total_wm_bits = self.wm_shape[0] * self.wm_shape[1]

        bh, bw = self.block_shape

        for i in range(self.length):
            self.random_dct.shuffle(index)
            
            r_idx = self.block_add_index0[i]
            c_idx = self.block_add_index1[i]
            r_start = r_idx * bh
            c_start = c_idx * bw
            
            is_ignored = False
            if r_start < self.ignore_mask.shape[0] and c_start < self.ignore_mask.shape[1]:
                local_mask = self.ignore_mask[r_start:r_start+bh, c_start:c_start+bw]
                if np.mean(local_mask) > 0.5:
                    is_ignored = True
            
            if is_ignored: continue

            wm_Y = self.block_get_wm(ha_Y_block[r_idx, c_idx], index)
            wm_idx = i % total_wm_bits
            self.wm_votes[wm_idx].append(wm_Y)

        extract_wm = np.zeros(total_wm_bits)
        for i in range(total_wm_bits):
            if i in self.wm_votes and len(self.wm_votes[i]) > 0:
                extract_wm[i] = np.median(self.wm_votes[i])
            else:
                extract_wm[i] = 0 

        wm_index = np.arange(extract_wm.size)
        self.random_wm = np.random.RandomState(self.random_seed_wm)
        self.random_wm.shuffle(wm_index)
        
        final_wm = np.zeros_like(extract_wm)
        final_wm[wm_index] = extract_wm
        final_wm[final_wm >= 127] = 255
        final_wm[final_wm < 127] = 0

        cv_imwrite(out_wm_name, final_wm.reshape(self.wm_shape[0],self.wm_shape[1]))

        # test ncc
        if ori_wm_path:
            print("【评价】图像保真度 NCC (原水印 vs 提取水印): ")
            self.test_ncc(ori_wm_path, out_wm_name)

    def diagnose_detailed(self, embed_img_path, ori_img_path, wm_path, save_vis_path="error_vis.png", is_real=False):
        """
        修正后的诊断函数：逻辑必须完全模仿 extract
        """
        print("="*30 + " DFT 深度诊断报告 " + "="*30)
        
        vis_img = cv_imread(ori_img_path)
        if vis_img is None: return
        scale_factor = 2 ** self.dwt_deep
        
        wm_ori = cv_imread(wm_path)[:,:,0]
        wm_flatten = wm_ori.flatten()
        if self.random_seed_wm:
            np.random.RandomState(self.random_seed_wm).shuffle(wm_flatten)

        # 1. 准备数据 (完全复用 extract 的前处理)
        def get_ha_Y(filename, is_real_mode=False):
            img = cv_imread(filename).astype(np.float32)
            if self.color_mod == 'YUV': img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            y = img[:,:,0]
            
            # Padding
            f = 2**self.dwt_deep
            if not y.shape[0]%f==0: y = np.concatenate((y,np.zeros((f-y.shape[0]%f,y.shape[1]),dtype=y.dtype)),axis=0)
            if not y.shape[1]%f==0: y = np.concatenate((y,np.zeros((y.shape[0],f-y.shape[1]),dtype=y.dtype)),axis=1)
            
            # Mask (based on this image)
            self.generate_ignore_mask(y)
            
            if is_real_mode:
                mask_full = cv2.resize(self.ignore_mask.astype(np.uint8), (y.shape[1], y.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
                y = self.rank_quantizer.apply(y, ignore_mask=mask_full)
            
            # DWT
            ll = dwt2(y, 'haar')[0]
            for _ in range(self.dwt_deep-1): ll = dwt2(ll, 'haar')[0]
            return ll

        ha_Y_ori = get_ha_Y(ori_img_path, False)
        ha_Y_emb = get_ha_Y(embed_img_path, is_real) # 待测图
        
        # 2. 初始化索引 (关键！)
        self.init_block_add_index(ha_Y_ori.shape)
        
        # 3. 准备随机序列 (关键！)
        self.random_dct = np.random.RandomState(self.random_seed_dct)
        pixel_index = np.arange(self.block_shape[0]*self.block_shape[1])
        
        # 4. 遍历
        bh, bw = self.block_shape
        error_count = 0
        valid_blocks_count = 0
        
        print(f"{'ID':<6} | {'Exp':<3} {'Get':<3} | {'Mag_Ori':<8} {'Mag_New':<8} {'Diff':<6} | {'Err'}")
        
        for i in range(self.length):
            # 必须模拟 extract 的 shuffle 过程
            self.random_dct.shuffle(pixel_index)
            
            r_idx = self.block_add_index0[i]
            c_idx = self.block_add_index1[i]
            r_start = r_idx * bh
            c_start = c_idx * bw
            
            # Mask Check
            is_ignored = False
            if r_start < self.ignore_mask.shape[0] and c_start < self.ignore_mask.shape[1]:
                local_mask = self.ignore_mask[r_start:r_start+bh, c_start:c_start+bw]
                if np.mean(local_mask) > 0.5: is_ignored = True
            
            if is_ignored:
                # 绘制灰色框
                y = int(r_idx * bh * scale_factor)
                x = int(c_idx * bw * scale_factor)
                cv2.rectangle(vis_img, (x, y), (x + int(bw*scale_factor), y + int(bh*scale_factor)), (128, 128, 128), 1)
                continue

            valid_blocks_count += 1
            
            b_o = ha_Y_ori[r_idx*bh:(r_idx+1)*bh, c_idx*bw:(c_idx+1)*bw]
            b_e = ha_Y_emb[r_idx*bh:(r_idx+1)*bh, c_idx*bw:(c_idx+1)*bw]
            
            dft_o = cv2.dft(b_o.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
            mag_o = cv2.magnitude(dft_o[:,:,0], dft_o[:,:,1])[0,0]
            
            dft_e = cv2.dft(b_e.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
            mag_e = cv2.magnitude(dft_e[:,:,0], dft_e[:,:,1])[0,0]
            
            expected = wm_flatten[i % len(wm_flatten)]
            extracted = 255 if mag_e % self.mod > self.mod / 2 else 0
            
            exp_val = 255 if expected >= 128 else 0
            
            if exp_val != extracted:
                error_count += 1
                # 绘制红框
                y = int(r_idx * bh * scale_factor)
                x = int(c_idx * bw * scale_factor)
                cv2.rectangle(vis_img, (x, y), (x + int(bw*scale_factor), y + int(bh*scale_factor)), (0, 0, 255), 2)
                
                if error_count < 20: # 避免刷屏
                    print(f"{i:<6} | {1 if exp_val else 0:<3} {1 if extracted else 0:<3} | {mag_o:<8.1f} {mag_e:<8.1f} {mag_e-mag_o:<6.1f} | ERR")

        print("-" * 100)
        if valid_blocks_count > 0:
            print(f"检查总块数: {valid_blocks_count}")
            print(f"错误率: {error_count/valid_blocks_count:.2%}")
        else:
            print("警告：未检测到有效块")
            
        cv_imwrite(save_vis_path, vis_img)

    def NCC(self,A,B):
        cross_mul_sum=((A-A.mean())*(B-B.mean())).sum()
        cross_square_sum = np.sqrt((np.square(A-(A.mean())).sum())*(np.square(B-(B.mean())).sum()))
        return cross_mul_sum/cross_square_sum

    def test_ncc(self,filename1,filename2):
        a = cv_imread(filename1)
        b = cv_imread(filename2)

        # 稳健性检查：判断是彩色图还是灰度图
        if len(a.shape) == 3 and a.shape[2] == 3:
            # 如果是彩色二维码对比
            for i in range(3):
                channel_name = ['Blue', 'Green', 'Red'][i]
                score = self.NCC(a[:,:,i], b[:,:,i])
                print(f"NCC: {score:.6f}")
        else:
            # 如果是单通道水印对比
            # a 可能读进来是 (H, W, 3) 但三个通道一样，也可能是 (H, W)
            img1 = a[:,:,0] if len(a.shape) == 3 else a
            img2 = b[:,:,0] if len(b.shape) == 3 else b
            score = self.NCC(img1, img2)
            print(f"NCC: {score:.6f}")

        # # 2. 计算 PSNR 和 SSIM (基于整体视觉)
        # psnr_val = self.calculate_psnr(a, b)
        # ssim_val = self.calculate_ssim(a, b)
        
        # print(f"整体 PSNR: {psnr_val:.2f} dB")
        # print(f"整体 SSIM: {ssim_val:.6f}")


    @staticmethod
    def calculate_psnr(img_ori, img_embed):
        """
        计算峰值信噪比 (PSNR)
        """
        # 确保转为灰度或统一通道
        if len(img_ori.shape) == 3:
            img_ori = cv2.cvtColor(img_ori.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if len(img_embed.shape) == 3:
            img_embed = cv2.cvtColor(img_embed.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            
        # 统一尺寸
        if img_ori.shape != img_embed.shape:
            img_embed = cv2.resize(img_embed, (img_ori.shape[1], img_ori.shape[0]))
            
        return psnr_func(img_ori, img_embed, data_range=255)

    @staticmethod
    def calculate_ssim(img_ori, img_embed):
        """
        计算结构相似性指数 (SSIM)
        """
        if len(img_ori.shape) == 3:
            img_ori = cv2.cvtColor(img_ori.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if len(img_embed.shape) == 3:
            img_embed = cv2.cvtColor(img_embed.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            
        if img_ori.shape != img_embed.shape:
            img_embed = cv2.resize(img_embed, (img_ori.shape[1], img_ori.shape[0]))
            
        return ssim_func(img_ori, img_embed)
            
            



if __name__=="__main__":
    multiprocessing.freeze_support()
    
    # 配置区
    CONFIG = {
        'ori_path': ".\data\ourdata\prep_code/fixed_QR_Code3.png",      # 原二维码（未加水印，已经过预处理）

        # 'wm_path': ".\data\ourdata\watermark\wm.png",                # 原水印
        'wm_path': ".\data\ourdata\watermark\digit_wm/49.png",                # 原水印


        'out_embed': ".\data\ourdata\output\out_code/out_test.png",             # 加水印后的二维码
        # 'sim_reality': ".\data\ourdata\prep_code/fixed_code_sc349xiao1.png",        # 屏摄后的加水印二维码图片(已经过预处理)
        'sim_reality': "",

        'out_extract': ".\data\ourdata\output\out_digit_code/out_digit_test.png",               # 提取出来的水印（非屏摄提取）
        'out_real_extract': ".\data\ourdata\output\out_screen_code/out_screen_test.png",     # 提取出来的水印（屏摄提取）
    }

    # 1. 初始化
    # 建议 mod 适当调大以抵抗屏摄干扰
    bwm = watermark(random_seed_wm=4399, random_seed_dct=2333, mod=2048, dwt_deep=1)
    
    # 2. 嵌入
    if os.path.exists(CONFIG['wm_path']) and os.path.exists(CONFIG['ori_path']):
        bwm.read_ori_img(CONFIG['ori_path'])
        bwm.read_wm(CONFIG['wm_path'])
        
        # 嵌入并获取图像 NCC
        bwm.embed(CONFIG['out_embed'], CONFIG['ori_path'])
        print("============================ 嵌入完成！ ============================")


        # 3. 提取并获取水印 NCC(普通)
        print("\n--- 普通提取测试 ---")
        bwm.extract(CONFIG['out_embed'], CONFIG['out_extract'], 
                    is_real=False, ori_wm_path=CONFIG['wm_path'])
        
        # # 4. 如果有屏摄图测试
        if os.path.exists(CONFIG['sim_reality']):
            print("\n--- 屏摄提取测试 ---")
            bwm.extract(CONFIG['sim_reality'], CONFIG['out_real_extract'], 
                        is_real=True, ori_wm_path=CONFIG['wm_path'])
            
        print("============================ 提取完成！ ============================")
    else:
        print("请检查输入文件路径是否存在。")
        


    # 1. 诊断刚生成的无损嵌入图 (理论上错误率应为 0.00%)
    bwm.diagnose_detailed(CONFIG['out_embed'], CONFIG['ori_path'], CONFIG['wm_path'], 
                save_vis_path="error_vis_embed.png", is_real=False)

    # # 2. 诊断屏摄/模拟后的图 (开启 is_real=True 以启用光照重组)
    if os.path.exists(CONFIG['sim_reality']):
        bwm.diagnose_detailed(CONFIG['sim_reality'], CONFIG['ori_path'], CONFIG['wm_path'], 
                    save_vis_path="error_vis_real.png", is_real=True)
        
