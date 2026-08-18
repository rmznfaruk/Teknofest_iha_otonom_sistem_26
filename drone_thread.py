import time
import cv2
import traceback
from PyQt6 import QtCore
import numpy as np

import sys
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from detector import Detector
from tracker import MultiObjectTracker
from target_selector import TargetSelector, TargetLossState
from pid_controller import DualAxisPID
from mission_controller import MissionController, MissionState
from utils import Visualizer, load_config
from drone_main import CameraFreezeDetector, FalsePositiveFilter
from obstacle_manager import ObstacleManager


class DroneThread(QtCore.QThread):
    # Arayuze fotograf gondermek icin signal (RGB formatinda QImage'a cevrilecek frame)
    frame_processed = QtCore.pyqtSignal(np.ndarray)
    
    # Arayuze log / bilgi mesaji gondermek icin signal
    log_msg = QtCore.pyqtSignal(str)

    def __init__(self, config_path=None):
        super().__init__()
        self.config_path = config_path or os.path.join(BASE_DIR, "config.yaml")
        self.is_running = False
        
        # Arayuzden gelen gorev parametreleri
        self.gorev_aktif = False
        self.kisa_kenar = 0
        self.uzun_kenar = 0
        self.drone_irtifa = 0
        self.hedef_lat = 0.0
        self.hedef_lon = 0.0
        
        self.gorev_baslama_zamani = 0.0
        self.hedef_navigasyon_basladi = False



        # Bilesenler
        self.detector = None
        self.tracker = None
        self.visualizer = None
        self.selector = None
        self.pid = None
        self.mission = None
        self.freeze_detector = None
        self.fp_filter = None
        self.obstacle_manager = None
        self.cap = None

    def log(self, text):
        print(text) # Terminale de bas
        self.log_msg.emit(text)

    def setup_components(self):
        """Tum AI ve Kontrol bilesenlerini baslatir"""
        try:
            self.log("[DroneThread] Bilesenler yukleniyor, lutfen bekleyin...")
            cfg = load_config(self.config_path)

            # Model params
            weights = cfg.get("model", {}).get("weights", "best.pt")
            if not os.path.isabs(weights):
                weights = os.path.join(BASE_DIR, weights)
            
            # Bilesenleri olustur
            try:
                self.detector = Detector(weights=weights, device="auto", confidence=0.30, iou=0.45)
            except Exception as e:
                self.log(f"[UYARI] YOLO modeli yüklenemedi: {e}")
                self.detector = None
            self.tracker = MultiObjectTracker(track_buffer=180, match_thresh=0.5, gmc_method="orb")
            self.visualizer = Visualizer()
            self.selector = TargetSelector(frame_w=1280, frame_h=720, coast_frames=12, search_timeout_frames=300)
            self.pid = DualAxisPID(kp=0.08, ki=0.005, kd=0.03, output_limit=2.0)
            
            mav_port = cfg.get("mavlink", {}).get("port", "COM5")
            mav_baud = cfg.get("mavlink", {}).get("baud", 115200)
            self.mission = MissionController(port=mav_port, baud=mav_baud)
            try:
                self.mission.start()
            except Exception as e:
                self.log(f"[UYARI] MissionController başlatılamadı: {e}")
            
            self.freeze_detector = CameraFreezeDetector(freeze_threshold=30)
            self.fp_filter = FalsePositiveFilter(window=60, max_rate=0.8)
            
            obs_enabled = cfg.get("obstacle_avoidance", {}).get("enabled", False)
            if obs_enabled:
                self.obstacle_manager = ObstacleManager(danger_area_ratio=0.20)
            
            self.log("[DroneThread] Bilesenler hazir.")
            return True
        except Exception as e:
            self.log(f"[HATA - DroneThread.setup_components] {e}")
            traceback.print_exc()
            return False

    def arm(self):
        if self.mission:
            self.mission.arm()
            self.log("[DroneThread] ARM komutu gonderildi.")

    def kill(self):
        if self.mission:
            self.mission.emergency("ARAYUZDEN ACIL DURUM TETIKLENDI!")
            self.log("[DroneThread] ACIL DURUM! Tum islemler durduruluyor.")

    def gorevi_baslat(self, kisa_kenar, uzun_kenar, drone_irtifa, hedef_lat, hedef_lon):
        self.kisa_kenar = kisa_kenar
        self.uzun_kenar = uzun_kenar
        self.drone_irtifa = drone_irtifa
        self.hedef_lat = hedef_lat
        self.hedef_lon = hedef_lon
        self.gorev_aktif = True
        self.gorev_baslama_zamani = time.perf_counter()
        self.hedef_navigasyon_basladi = False
        
        if self.mission:
            # Drone birakildiginda hemen tracking yapma, once stabilizasyon ve navigasyon
            self.mission.set_state(MissionState.IDLE)
            self.mission.hover() # İlk andaki savrulmayi durdurmak icin hover komutu
            
        self.log(f"[DroneThread] GOREV BASLADI! (Atis Stabilizasyonu basladi: 5s)")



    def run(self):
        self.is_running = True
        
        if not self.setup_components():
            self.is_running = False
            return

        # Kamerayi ac
        self.cap = cv2.VideoCapture(1) # Veya farkli bir index/video
        if not self.cap.isOpened():
            self.log("[UYARI - DroneThread] 1. indeksli kamera (Alt Drone) acilamadi! Sadece ana kamera ile calisiliyor olabilir.")
        else:
            self.log("[DroneThread] Kamera aktif. Dongu basliyor...")
        
        geofence_kuruldu = False

        while self.is_running:
            ret = False
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                
            if not ret:
                # Eger kamera yoksa veya frame alinamazsa, siyah bir placeholder uret
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(frame, "KAMERA BULUNAMADI (ALT DRONE)", (50, 360), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
                time.sleep(0.1)
                self.frame_processed.emit(frame)
                continue
                
            annotated_frame = frame.copy()
            
            # --- GEOFENCE KURULUMU ---
            if self.gorev_aktif and not geofence_kuruldu and self.mission:
                # Eger gps baglantisi kurulmus ve ev noktasi alinmissa (yani origin)
                telem = self.mission.get_telemetry()
                if telem.get("lat") and self.mission._home_lat is not None:
                    self.mission.set_geofence(float(self.kisa_kenar), float(self.uzun_kenar))
                    geofence_kuruldu = True
                    self.log("[DroneThread] Geofence basariyla aktif edildi.")

            
            # --- KAMERA DONMA KONTROLU ---
            if self.freeze_detector.check(frame):
                self.log("[UYARI] Kamera dondu!")
                self.frame_processed.emit(annotated_frame)
                time.sleep(0.05)
                continue

            # --- TESPIT VE TAKIP ---
            detections = []
            tracks = []
            is_avoiding = False
            
            if self.gorev_aktif:
                gecen_sure = time.perf_counter() - self.gorev_baslama_zamani
                
                # 1. Aşama: 5 saniyelik Stabilizasyon (Düşüş/Savrulma Toparlama)
                if gecen_sure < 5.0:
                    # Ekrana sadece goruntu bas, yapay zeka isleme yapma
                    self.frame_processed.emit(annotated_frame)
                    time.sleep(0.05)
                    continue
                    
                # 2. Aşama: Orijinal Hedefe Geri Uçuş (Navigasyon)
                if not self.hedef_navigasyon_basladi and self.mission:
                    self.mission.go_to_global_position(self.hedef_lat, self.hedef_lon, self.drone_irtifa)
                    self.hedef_navigasyon_basladi = True
                    self.log("[DroneThread] Stabilizasyon bitti. Hedef koordinata ucusa baslandi!")
                    
                if self.mission and self.mission.state == MissionState.NAVIGATING:
                    mesafe = self.mission.get_distance_to_location(self.hedef_lat, self.hedef_lon)
                    # Hedefe 10 metre (veya daha az) yaklasildiysa takibe basla
                    if mesafe < 10.0:
                        self.mission.set_state(MissionState.TRACKING)
                        self.log(f"[DroneThread] Hedefe ulasildi (Mesafe: {mesafe:.1f}m). Kamerayla tarama (TRACKING) basliyor!")
                    else:
                        # Navigasyon sirasinda yorucu yapay zeka islemlerini atla, sadece kamerayi goster
                        self.frame_processed.emit(annotated_frame)
                        time.sleep(0.05)
                        continue

                # 3. Aşama: Kameradan Hedef Bulma ve Takip (TRACKING / CENTERING)
                try:
                    if self.detector is not None:
                        detections = self.detector.detect(frame)
                    else:
                        detections = []
                    
                    # Engel kacinma
                    if self.obstacle_manager is not None:
                        is_danger, direction = self.obstacle_manager.check_obstacles(detections, frame.shape)
                        if is_danger:
                            self.pid.reset()
                            self.mission.avoid_obstacle(direction, 1.5, -1.0)
                            is_avoiding = True
                            self.log(f"[DroneThread] ENGEL KACINMA AKTIF! Yon: {direction}")
                    
                    if not is_avoiding:
                        tracks = self.tracker.update(detections, frame)
                        
                        target = self.selector.select(tracks, frame.shape)
                        error_x, error_y = self.selector.get_error(target, frame.shape)
                        loss_state = self.selector.loss_state
                        
                        if target is not None:
                            self.mission.notify_frame_found()
                            self.mission.set_state(MissionState.CENTERING)
                            
                            vx = self.pid.axis_y.update(error_y)
                            vy = self.pid.axis_x.update(error_x)
                            self.mission.set_velocity(vx, vy, 0.0)
                        else:
                            self.mission.notify_frame_lost()
                            self.pid.reset()
                            self.mission.set_state(MissionState.TRACKING)
                            self.mission.hover()
                            
                        if hasattr(target, 'tlbr'):
                            x1, y1, x2, y2 = map(int, target.tlbr)
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        elif hasattr(target, 'bbox'):
                            x1, y1, x2, y2 = map(int, target.bbox)
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        elif isinstance(target, (list, tuple)) and len(target) >= 4:
                            x1, y1, x2, y2 = map(int, target[:4])
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                except Exception as e:
                    self.log(f"[HATA - AI Dongusu] {e}")
                    traceback.print_exc()

            if self.mission:
                cv2.putText(annotated_frame, f"State: {self.mission.state.name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            self.frame_processed.emit(annotated_frame)
            time.sleep(0.01)

        self.cap.release()
        if self.mission:
            self.mission.stop()
        self.log("[DroneThread] Is parcacigi durduruldu.")

    def stop(self):
        self.is_running = False
