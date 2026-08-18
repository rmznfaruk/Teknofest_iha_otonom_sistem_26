"""
obstacle_manager.py
-------------------
Teknofest 2026 - Kamerasiz (Vision-based) Engel Kacinma Yoneticisi

Bu modul, YOLO tespitlerinden "engel" sinifina girenleri inceler.
Eger engel tehlikeli boyutta yaklasmissa kacinma yonunu hesaplar.
"""

import traceback

class ObstacleManager:
    def __init__(self, danger_area_ratio: float = 0.20):
        """
        Engel yoneticisini baslatir.
        
        Args:
            danger_area_ratio: Engelin ekran alanina orani bu degeri
                               gecerse tehlikeli kabul edilir (0.20 = %20)
        """
        try:
            self.danger_area_ratio = danger_area_ratio
            
            # YOLO modelindeki engel sayilabilecek sinif isimleri
            # Modelinizdeki gercek sinif isimlerine gore burayi genisletebilirsiniz
            self.obstacle_classes = ["engel", "agac", "direk", "kus", "iha", "drone", "obstacle"]
            
        except Exception as e:
            print(f'[HATA - ObstacleManager.__init__] {e}')
            traceback.print_exc()
            raise

    def check_obstacles(self, detections: list, frame_shape: tuple) -> tuple[bool, str]:
        """
        Gelen tespitleri inceler ve tehlikeli engel varsa kacinma yonu onerir.
        
        Args:
            detections: YOLO'dan donen liste (bbox, class_name vb.)
            frame_shape: (h, w, c) goruntu boyutu
            
        Returns:
            (is_danger, direction)
            is_danger: Tehlikeli bir engel var mi? (True/False)
            direction: Kacinma yonu ("LEFT", "RIGHT", "UP" veya None)
        """
        try:
            h, w = frame_shape[:2]
            frame_area = w * h
            
            largest_obstacle = None
            max_area = 0
            
            # 1. Tum tespitleri tara ve en buyuk engeli bul
            for det in detections:
                cls_name = str(det.get("class_name", "")).lower()
                
                # Sadece engel siniflarini dikkate al
                if any(obs_name in cls_name for obs_name in self.obstacle_classes):
                    x1, y1, x2, y2 = det["bbox"]
                    obs_area = (x2 - x1) * (y2 - y1)
                    
                    if obs_area > max_area:
                        max_area = obs_area
                        largest_obstacle = det
            
            # 2. Engel bulunamadiysa veya cok kucukse guvenli don
            if largest_obstacle is None:
                return False, None
                
            area_ratio = max_area / frame_area
            
            # Engel tehlike esiginin altindaysa (uzaktaysa) sorun yok
            if area_ratio < self.danger_area_ratio:
                return False, None
                
            # 3. Engel tehlikeli boyutta! Kacinma yonunu belirle
            x1, y1, x2, y2 = largest_obstacle["bbox"]
            obs_cx = (x1 + x2) / 2.0
            
            # Engel ekranin saginda mi solunda mi?
            # Drone engelin tersi yonune kacmali
            center_x = w / 2.0
            
            if obs_cx > center_x + (w * 0.1):
                # Engel sagda -> Sola kac
                return True, "LEFT"
            elif obs_cx < center_x - (w * 0.1):
                # Engel solda -> Saga kac
                return True, "RIGHT"
            else:
                # Engel tam karsida -> Uzerinden atla (Yukari tırman)
                return True, "UP"
                
        except Exception as e:
            print(f'[HATA - ObstacleManager.check_obstacles] {e}')
            traceback.print_exc()
            return False, None
