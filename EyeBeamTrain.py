import cv2
import mediapipe as mp
import time
import math
import numpy as np
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import ctypes

# ==========================================
# ★設定セクション (CONFIG)★
# ==========================================
class AppConfig:
    # --- カメラ設定 ---
    CAMERA_ID = 0
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    
    # --- フィルタ設定 ---
    FILTER_MIN_CUTOFF = 0.01  
    FILTER_BETA = 0.05        

    # --- スムージング設定 ---
    AVERAGING_WINDOW = 5      
    LERP_FACTOR = 0.2         
    DEADZONE_THRESHOLD = 5.0 

    # --- キャリブレーション設定 ---
    CALIB_PADDING_RATIO = 0.05
    CALIB_TOTAL_FRAMES = 40   
    CALIB_WAIT_FRAMES = 20    
    OUTLIER_SIGMA = 2.0       

    # --- その他 ---
    BLINK_THRESHOLD = 0.18    
    TRAIL_LENGTH = 10         

# ==========================================
# 1. フィルタ & 特徴量抽出
# ==========================================
class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def __call__(self, x, t):
        if self.t_prev is None:
            self.t_prev = t
            self.x_prev = x
            self.dx_prev = 0
            return x
        dt = t - self.t_prev
        if dt <= 0: return self.x_prev
        dx = (x - self.x_prev) / dt
        edx = self._low_pass_filter(dx, self.dx_prev, dt, self.d_cutoff)
        cutoff = self.min_cutoff + self.beta * abs(edx)
        x_filtered = self._low_pass_filter(x, self.x_prev, dt, cutoff)
        self.x_prev = x_filtered
        self.dx_prev = edx
        self.t_prev = t
        return x_filtered

    def _low_pass_filter(self, x, x_prev, dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        alpha = dt / (tau + dt)
        return alpha * x + (1.0 - alpha) * x_prev

@dataclass
class GazeFeature:
    eye_x: float
    eye_y: float
    head_yaw_ratio: float   # 鼻と左右頬の距離比率
    head_pitch_ratio: float # 鼻と額・顎の距離比率
    
    def to_vector(self) -> np.ndarray:
        ex, ey = self.eye_x, self.eye_y
        hr, vr = self.head_yaw_ratio, self.head_pitch_ratio
        
        # 多項式特徴量 + 相互作用項
        # 顔向きの比率(hr, vr)と視線の比率(ex, ey)を組み合わせる
        return np.array([
            1, 
            ex, ey, hr, vr, 
            ex*ey, ex*hr, ey*vr,
            ex**2, ey**2, hr**2, vr**2
        ])

class FeatureExtractor:
    def __init__(self):
        # MediaPipe Mesh Indices
        self.LEFT_EYE = {"P": 468, "I": 33, "O": 133, "T": 159, "B": 145}
        self.RIGHT_EYE = {"P": 473, "I": 362, "O": 263, "T": 386, "B": 374}
        
        # Face Pose Landmarks for Distance Ratios
        self.IDX_NOSE = 1
        self.IDX_CHIN = 152
        self.IDX_FOREHEAD = 10
        self.IDX_R_CHEEK = 234  # Image coordinates left (User's right)
        self.IDX_L_CHEEK = 454  # Image coordinates right (User's left)

    def get_eye_openness(self, eye_dict, landmarks) -> float:
        pt = landmarks
        p_top = np.array([pt[eye_dict["T"]].x, pt[eye_dict["T"]].y])
        p_bot = np.array([pt[eye_dict["B"]].x, pt[eye_dict["B"]].y])
        p_inn = np.array([pt[eye_dict["I"]].x, pt[eye_dict["I"]].y])
        p_out = np.array([pt[eye_dict["O"]].x, pt[eye_dict["O"]].y])
        h = np.linalg.norm(p_top - p_bot)
        w = np.linalg.norm(p_inn - p_out)
        return h / w if w > 0 else 0

    def get_eye_ratio(self, eye_dict, landmarks) -> Tuple[float, float]:
        p_iris = np.array([landmarks[eye_dict["P"]].x, landmarks[eye_dict["P"]].y])
        p_inner = np.array([landmarks[eye_dict["I"]].x, landmarks[eye_dict["I"]].y])
        p_outer = np.array([landmarks[eye_dict["O"]].x, landmarks[eye_dict["O"]].y])
        eye_width = np.linalg.norm(p_inner - p_outer)
        if eye_width == 0: return 0.0, 0.0
        eye_vec = p_outer - p_inner
        iris_vec = p_iris - p_inner
        scalar_proj = np.dot(iris_vec, eye_vec) / np.dot(eye_vec, eye_vec)
        cross_prod = eye_vec[0] * iris_vec[1] - eye_vec[1] * iris_vec[0]
        y_ratio = cross_prod / (eye_width * eye_width)
        return scalar_proj, y_ratio

    def get_head_pose_ratios(self, landmarks) -> Tuple[float, float]:
        """
        鼻先に対する顎先，右頬左頬，おでこ上部の距離の比率を計算する
        """
        def get_pt(idx):
            return np.array([landmarks[idx].x, landmarks[idx].y])

        p_nose = get_pt(self.IDX_NOSE)
        p_chin = get_pt(self.IDX_CHIN)
        p_forehead = get_pt(self.IDX_FOREHEAD)
        p_r_cheek = get_pt(self.IDX_R_CHEEK) # Actual Right cheek (screen left)
        p_l_cheek = get_pt(self.IDX_L_CHEEK) # Actual Left cheek (screen right)

        # Distances
        d_chin = np.linalg.norm(p_nose - p_chin)
        d_forehead = np.linalg.norm(p_nose - p_forehead)
        d_r_cheek = np.linalg.norm(p_nose - p_r_cheek)
        d_l_cheek = np.linalg.norm(p_nose - p_l_cheek)

        # Avoid division by zero
        epsilon = 1e-6

        # Ratio Horizontal: (Nose-Right) / (Nose-Left)
        # 真正面で1.0付近。右を向くとRightが短くなり比率は下がる。
        yaw_ratio = d_r_cheek / (d_l_cheek + epsilon)

        # Ratio Vertical: (Nose-Forehead) / (Nose-Chin)
        # 上を向くとForeheadが短くなり比率は下がる。
        pitch_ratio = d_forehead / (d_chin + epsilon)

        return yaw_ratio, pitch_ratio

    def extract(self, landmarks) -> Optional[GazeFeature]:
        ear_l = self.get_eye_openness(self.LEFT_EYE, landmarks)
        ear_r = self.get_eye_openness(self.RIGHT_EYE, landmarks)
        if (ear_l + ear_r) / 2.0 < AppConfig.BLINK_THRESHOLD: return None

        lx, ly = self.get_eye_ratio(self.LEFT_EYE, landmarks)
        rx, ry = self.get_eye_ratio(self.RIGHT_EYE, landmarks)
        avg_ex = (lx + rx) / 2.0
        avg_ey = (ly + ry) / 2.0
        
        # New: Head pose based on distance ratios
        h_yaw_r, h_pitch_r = self.get_head_pose_ratios(landmarks)
        
        return GazeFeature(avg_ex, avg_ey, h_yaw_r, h_pitch_r)

# ==========================================
# 2. 回帰モデル (動的キャリブレーション対応)
# ==========================================
class CalibrationModel:
    def __init__(self):
        self.weights_x: Optional[np.ndarray] = None
        self.weights_y: Optional[np.ndarray] = None
        self.is_calibrated = False
        
        # 学習データの永続保持 (再学習用)
        self.X_data: List[np.ndarray] = []
        self.Y_x_data: List[float] = []
        self.Y_y_data: List[float] = []
    
    def reset(self):
        self.X_data = []
        self.Y_x_data = []
        self.Y_y_data = []
        self.is_calibrated = False

    def add_sample_batch(self, raw_features: List[GazeFeature], target_pos: Tuple[int, int]):
        """バッチでデータを追加（初期キャリブレーション用）"""
        if not raw_features: return
        
        # 外れ値除去
        vectors = np.array([f.to_vector() for f in raw_features])
        mean = np.mean(vectors, axis=0)
        std = np.std(vectors, axis=0)
        mask = np.all(np.abs(vectors - mean) < AppConfig.OUTLIER_SIGMA * std + 1e-6, axis=1)
        valid_vectors = vectors[mask]
        
        for vec in valid_vectors:
            self.X_data.append(vec)
            self.Y_x_data.append(target_pos[0])
            self.Y_y_data.append(target_pos[1])

    def add_single_sample(self, feature: GazeFeature, target_pos: Tuple[int, int]):
        """単一データを追加（動的キャリブレーション用）"""
        self.X_data.append(feature.to_vector())
        self.Y_x_data.append(target_pos[0])
        self.Y_y_data.append(target_pos[1])

    def train(self):
        if len(self.X_data) < 10: return
        
        X = np.array(self.X_data)
        Y_x = np.array(self.Y_x_data)
        Y_y = np.array(self.Y_y_data)
        
        # 正則化項付き最小二乗法 (Ridge Regression) を推奨するが、
        # ここでは単純なlstsqを使用（データ数が増えれば安定する）
        try:
            self.weights_x, _, _, _ = np.linalg.lstsq(X, Y_x, rcond=None)
            self.weights_y, _, _, _ = np.linalg.lstsq(X, Y_y, rcond=None)
            self.is_calibrated = True
            print(f"Model Updated. Samples: {len(X)}")
        except Exception as e:
            print(f"Training Error: {e}")

    def predict(self, feature: GazeFeature) -> Tuple[float, float]:
        if not self.is_calibrated: return 0.0, 0.0
        v = feature.to_vector()
        pred_x = np.dot(v, self.weights_x)
        pred_y = np.dot(v, self.weights_y)
        return pred_x, pred_y

# ==========================================
# 3. アプリケーション
# ==========================================
class GazeOverlayApp:
    def __init__(self):
        self.root = tk.Tk()
        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        
        self.root.overrideredirect(True)
        self.root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.root.wm_attributes("-topmost", True)
        
        # ★重要: クリックを受け取るために透明色設定のみ行い、
        # 入力透過 (WS_EX_TRANSPARENT) は適用しない。
        # 背景を特定の色（例:黒）にし、それを透明色として指定することで
        # 描画部分以外は見えなくなるが、ウィンドウ自体は存在しクリック可能となる。
        self.root.wm_attributes("-transparentcolor", "black")
        self.root.config(bg="black")

        self.canvas = tk.Canvas(self.root, width=self.screen_w, height=self.screen_h, bg="black", highlightthickness=0)
        self.canvas.pack()
        
        # 動的キャリブレーション用: OSレベルのクリックスルーを設定
        self.make_window_click_through()
        self.was_left_pressed = False

        self.cap = cv2.VideoCapture(AppConfig.CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, AppConfig.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, AppConfig.CAMERA_HEIGHT)
        
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='face_landmarker.task'),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_mesh = FaceLandmarker.create_from_options(options)
        
        self.extractor = FeatureExtractor()
        self.model = CalibrationModel()
        
        self.filter_x = OneEuroFilter(min_cutoff=AppConfig.FILTER_MIN_CUTOFF, beta=AppConfig.FILTER_BETA)
        self.filter_y = OneEuroFilter(min_cutoff=AppConfig.FILTER_MIN_CUTOFF, beta=AppConfig.FILTER_BETA)

        self.history_x = deque(maxlen=AppConfig.AVERAGING_WINDOW)
        self.history_y = deque(maxlen=AppConfig.AVERAGING_WINDOW)
        
        self.state = "INIT"
        self.calib_points = self._generate_calib_points()
        self.calib_idx = 0
        self.calib_frame_count = 0
        self.raw_calib_buffer = [] # 現在のターゲット用のバッファ
        
        self.curr_sx, self.curr_sy = self.screen_w//2, self.screen_h//2
        self.last_feature: Optional[GazeFeature] = None # クリック時の学習用
        
        self.update_loop()

    def _generate_calib_points(self):
        pad_x = int(self.screen_w * AppConfig.CALIB_PADDING_RATIO)
        pad_y = int(self.screen_h * AppConfig.CALIB_PADDING_RATIO)
        sw, sh = self.screen_w, self.screen_h
        return [
            (pad_x, pad_y), (sw//2, pad_y), (sw-pad_x, pad_y),
            (pad_x, sh//2), (sw//2, sh//2), (sw-pad_x, sh//2),
            (pad_x, sh-pad_y), (sw//2, sh-pad_y), (sw-pad_x, sh-pad_y)
        ]

    def make_window_click_through(self):
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_LAYERED)
        except Exception as e:
            print("Failed to set click-through:", e)

    def on_click(self, x, y):
        """動的キャリブレーション: クリック位置を正解としてモデルを即時更新"""
        if self.state == "TRACKING" and self.last_feature:
            print(f"Dynamic Calibration: Added sample at ({x}, {y})")
            self.model.add_single_sample(self.last_feature, (x, y))
            self.model.train()
            
            # 視覚フィードバック
            r = 10
            self.canvas.create_oval(x-r, y-r, x+r, y+r, outline="magenta", width=2, tags="click_marker")
            self.root.after(500, lambda: self.canvas.delete("click_marker"))

    def check_global_input(self):
        # 左クリック監視 (VK_LBUTTON = 0x01)
        state = ctypes.windll.user32.GetAsyncKeyState(0x01)
        is_pressed = (state & 0x8000) != 0
        clicked = False
        cx, cy = 0, 0
        
        if is_pressed and not self.was_left_pressed:
            self.was_left_pressed = True
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            clicked, cx, cy = True, pt.x, pt.y
        elif not is_pressed:
            self.was_left_pressed = False
            
        # ESCキー監視 (VK_ESCAPE = 0x1B)
        esc_state = ctypes.windll.user32.GetAsyncKeyState(0x1B)
        if (esc_state & 0x8000) != 0:
            self.cleanup_and_exit()
            
        return clicked, cx, cy

    def update_loop(self):
        clicked, cx, cy = self.check_global_input()
        if clicked:
            if self.state == "INIT":
                self.start_calibration()
            elif self.state == "TRACKING":
                self.on_click(cx, cy)

        success, frame = self.cap.read()
        if success:
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.face_mesh.detect(mp_image)
            current_time = time.time()
            
            feature = None
            if results.face_landmarks:
                feature = self.extractor.extract(results.face_landmarks[0])
                self.last_feature = feature # クリック時のために保持
            
            self.draw_ui(feature, current_time)

        self.root.after(10, self.update_loop)

    def draw_ui(self, feature, current_time):
        self.canvas.delete("ui_layer") # "ui_layer"タグのついたものだけ消すなどの最適化が可能だが、今回は全消し
        self.canvas.delete("all")
        
        font_L = ("Helvetica", 24, "bold")
        
        # キーバインド処理（Windowフォーカスがある前提）
        # OpenCVのwaitKeyは使えないため、Tkinterのbindを利用するか、
        # ここではシンプルに状態遷移ロジックをClickベースにするか、キー状態を確認する
        # ※簡略化のため、INIT画面でクリックしたらキャリブレーション開始とする
        
        if self.state == "INIT":
            self.canvas.create_text(self.screen_w//2, self.screen_h//2, 
                                  text="Click Anywhere to Start Calibration\n(ESC to Quit)", 
                                  fill="#00FF00", font=font_L, justify="center")

        elif self.state == "CALIBRATING":
            
            if self.calib_idx < len(self.calib_points):
                tx, ty = self.calib_points[self.calib_idx]
                
                total_f = AppConfig.CALIB_TOTAL_FRAMES
                wait_f = AppConfig.CALIB_WAIT_FRAMES
                
                self.calib_frame_count += 1
                prog = self.calib_frame_count / total_f
                radius = 40 * (1.0 - prog) + 5
                
                self.canvas.create_oval(tx-radius, ty-radius, tx+radius, ty+radius, fill="red", outline="")
                self.canvas.create_oval(tx-3, ty-3, tx+3, ty+3, fill="white", outline="")
                
                if feature and self.calib_frame_count > wait_f:
                    self.raw_calib_buffer.append(feature)
                    rec_w = 90 * ((self.calib_frame_count - wait_f) / (total_f - wait_f))
                    self.canvas.create_rectangle(tx-45, ty+30, tx-45+rec_w, ty+35, fill="lime")

                if self.calib_frame_count >= total_f:
                    # この点のデータをモデルに追加
                    self.model.add_sample_batch(self.raw_calib_buffer, (tx, ty))
                    self.raw_calib_buffer = [] # バッファクリア
                    
                    self.calib_idx += 1
                    self.calib_frame_count = 0
            else:
                self.canvas.create_text(self.screen_w//2, self.screen_h//2, text="Training Model...", fill="yellow", font=font_L)
                self.root.update()
                self.model.train()
                self.state = "TRACKING"

        elif self.state == "TRACKING":
            if feature:
                raw_sx, raw_sy = self.model.predict(feature)
                
                fx = self.filter_x(raw_sx, current_time)
                fy = self.filter_y(raw_sy, current_time)
                
                self.history_x.append(fx)
                self.history_y.append(fy)
                target_x = sum(self.history_x) / len(self.history_x)
                target_y = sum(self.history_y) / len(self.history_y)
                
                # Smooth movement (Lerp)
                dist = math.hypot(target_x - self.curr_sx, target_y - self.curr_sy)
                if dist > AppConfig.DEADZONE_THRESHOLD:
                    lf = AppConfig.LERP_FACTOR
                    self.curr_sx += (target_x - self.curr_sx) * lf
                    self.curr_sy += (target_y - self.curr_sy) * lf
                
                self.curr_sx = float(np.clip(self.curr_sx, 0, self.screen_w))
                self.curr_sy = float(np.clip(self.curr_sy, 0, self.screen_h))
                
                cx, cy = int(self.curr_sx), int(self.curr_sy)
                self.canvas.create_oval(cx-15, cy-15, cx+15, cy+15, outline="cyan", width=3)
                self.canvas.create_line(cx-20, cy, cx+20, cy, fill="cyan")
                self.canvas.create_line(cx, cy-20, cx, cy+20, fill="cyan")
                
                # Debug Info
                debug_txt = f"YawR: {feature.head_yaw_ratio:.2f} PitchR: {feature.head_pitch_ratio:.2f}"
                self.canvas.create_text(cx, cy+30, text=debug_txt, fill="white", font=("Helvetica", 10))

    def start_calibration(self):
        self.state = "CALIBRATING"
        self.model.reset()
        self.calib_idx = 0
        self.calib_frame_count = 0
        self.raw_calib_buffer = []

    def cleanup_and_exit(self):
        self.cap.release()
        self.root.destroy()
        exit()

    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = GazeOverlayApp()
    app.run()