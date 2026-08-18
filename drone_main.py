"""
main.py
-------
Teknofest 2026 - Tam Entegrasyon
RPi4/5 + USB Kamera + Pixhawk (ArduPilot GUIDED)

Gercek drone/Pixhawk ile calistirilacak ana program.

Bu dosya tum sistemin kalbidir ve su bilesenleri birlestirerek calistirir:
  1. Detector   : YOLO ile plaka/hedef tespiti
  2. Tracker    : BoT-SORT ile coklu nesne takibi
  3. Selector   : En iyi hedefin secimi ve kilidi
  4. PID        : Hedefi merkezde tutmak icin hiz komutu
  5. Mission    : Pixhawk MAVLink kontrol ve guvenlik
  6. Visualizer : Canli goruntuleme ve kayit

Edge-case senaryolari (v2):
  - Kopru gecisinde hedef kaybı: uzatilmis coast suresi
  - Taramada hedef bulunamama: kademeli escalation
  - Kamera donmasi: ardisik ayni frame tespiti
  - Anormal tespit filtresi: false positive korumasi
  - Kademeli hedef kaybi: COAST -> SEARCH -> RETURN -> LOST
"""

import sys
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import time
import cv2
import argparse
import hashlib
import traceback
from pathlib import Path

from detector import Detector
from tracker import MultiObjectTracker
from utils import CSVLogger, FPSCounter, Visualizer, get_nested, load_config
from mission_controller import MissionController, MissionState
from target_selector import TargetSelector, TargetLossState
from pid_controller import DualAxisPID


# =============================================================================
# Komut Satiri Argumanlari
# =============================================================================
def parse_args():
    """
    Programin config, model ve simulasyon ayarlarini komut satirindan alir.

    Ornek kullanim:
        python main.py --config config.yaml --sim
        python main.py --weights best.pt --device cuda
    """
    try:
        parser = argparse.ArgumentParser(description="Teknofest 2026 MOT + Mission")
        parser.add_argument("--config",  type=str, default=os.path.join(BASE_DIR, "config.yaml"))
        parser.add_argument("--device",  type=str, choices=["auto","cpu","cuda","mps"])
        parser.add_argument("--weights", type=str)
        parser.add_argument("--sim", action="store_true",
                            help="Simulasyon modu - MAVLink komutlari gonderilmez")
        return parser.parse_args()
    except Exception as e:
        print(f'[HATA - main.parse_args] {e}')
        traceback.print_exc()
        raise


# =============================================================================
# Kamera Yonetimi
# =============================================================================
def open_usb_camera(cam_id, width, height, fps):
    """
    USB kamerayi acar; goruntu isleme zincirinin ilk veri kaynagidir.

    Kamera acilamazsa RuntimeError firlatir.
    Buffer boyutu 1'e ayarlanir -> minimum gecikme (latency).

    Args:
        cam_id: Kamera index'i (genelde 0)
        width: Istenen goruntu genisligi (piksel)
        height: Istenen goruntu yuksekligi (piksel)
        fps: Istenen kare hizi

    Returns:
        cv2.VideoCapture nesnesi

    Raises:
        RuntimeError: Kamera acilamazsa
    """
    try:
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise RuntimeError(f"USB kamera acilamadi (id={cam_id})")

        # Kamera ozelliklerini ayarla
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS,          fps)
        # Buffer 1 = her zaman en son frame alinir, gecikme minimumda kalir
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        # Gercekte ayarlanan degerleri oku (kamera talep edilen degeri desteklemeyebilir)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = cap.get(cv2.CAP_PROP_FPS)
        print(f"[Kamera] Acildi: {w}x{h} @ {f:.0f}fps")
        return cap
    except Exception as e:
        print(f'[HATA - main.open_usb_camera] {e}')
        traceback.print_exc()
        raise


def open_writer(cap, output_path, measured_fps=0.0):
    """
    Ucus/test videosunu kaydetmek icin cikis dosyasini hazirlar.

    Olculen FPS kullanilir; yoksa kamera FPS'i, o da yoksa 30 varsayilan.

    Args:
        cap: VideoCapture nesnesi (boyut bilgisi icin)
        output_path: Cikis video dosya yolu
        measured_fps: Olculen gercek FPS (varsa)

    Returns:
        cv2.VideoWriter nesnesi
    """
    try:
        w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cfps = cap.get(cv2.CAP_PROP_FPS)
        fps  = measured_fps if measured_fps > 1.0 else (cfps if cfps > 1.0 else 30.0)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        print(f"[Kayit] {output_path} ({w}x{h} @ {fps:.0f}fps)")
        return writer
    except Exception as e:
        print(f'[HATA - main.open_writer] {e}')
        traceback.print_exc()
        return None


# =============================================================================
# Kamera Donma Tespit Edici
# =============================================================================
class CameraFreezeDetector:
    """
    Kameranin donup donmadigini kontrol eder.

    OLMAZSA OLMAZ: Kamera donarsa drone kor kalir ve son komutu
    tekrarlamaya devam eder, bu cok tehlikelidir.

    Calisma mantigi:
    - Her frame'in hash'i hesaplanir
    - Ardisik ayni hash gelirse sayac artar
    - Sayac esige ulasirsa kamera donmus demektir

    Ornek: 30 frame boyunca ayni goruntu = kamera dondu
    """

    def __init__(self, freeze_threshold: int = 30):
        """
        Args:
            freeze_threshold: Kac ardisik ayni frame donmus sayilir
        """
        try:
            self._threshold = freeze_threshold
            self._last_hash = None     # Onceki frame'in hash degeri
            self._freeze_count = 0     # Ardisik ayni frame sayaci
            self._is_frozen = False    # Donma durumu bayragi
        except Exception as e:
            print(f'[HATA - main.CameraFreezeDetector.__init__] {e}')
            traceback.print_exc()
            raise

    def check(self, frame) -> bool:
        """
        Yeni frame'i kontrol eder, donma durumunu dondurur.

        Performans icin frame'in 1/16 boyutunda kucultulen halinin
        hash'i alinir (tum pikselleri karsilastirmaktan hizli).

        Args:
            frame: Kamera frame'i (numpy array)

        Returns:
            True = kamera donmus, False = normal calisiyor
        """
        try:
            # Frame'i kucult ve hash'ini al (performans icin)
            small = cv2.resize(frame, (80, 45))
            frame_hash = hashlib.md5(small.tobytes()).hexdigest()

            if frame_hash == self._last_hash:
                # Ayni goruntu tekrar geldi
                self._freeze_count += 1
            else:
                # Farkli goruntu -> normal
                self._freeze_count = 0
                self._is_frozen = False

            self._last_hash = frame_hash

            # Esik asildiysa donmus
            if self._freeze_count >= self._threshold:
                if not self._is_frozen:
                    print(f"[UYARI] Kamera donmasi tespit edildi! "
                          f"({self._freeze_count} ardisik ayni frame)")
                self._is_frozen = True
                return True

            return False
        except Exception as e:
            print(f'[HATA - main.CameraFreezeDetector.check] {e}')
            traceback.print_exc()
            return False

    @property
    def is_frozen(self) -> bool:
        """Kameranin donuk olup olmadigini dondurur."""
        try:
            return self._is_frozen
        except Exception as e:
            print(f'[HATA - main.CameraFreezeDetector.is_frozen] {e}')
            traceback.print_exc()
            return False


# =============================================================================
# False Positive Filtresi
# =============================================================================
class FalsePositiveFilter:
    """
    Anormal tespit oranini kontrol eder.

    OLMAZSA OLMAZ: Model surekli yanlis hedef tespit ederse
    drone yanlis yere gider. Bu filtre tespit oranindaki
    anormallikleri yakalar.

    Son N frame'deki tespit sayisi ortalamasindan sapma olculur.
    """

    def __init__(self, window: int = 60, max_rate: float = 0.8):
        """
        Args:
            window: Degerlendirme penceresi (frame sayisi)
            max_rate: Maksimum izin verilen tespit orani (0-1)
                      0.8 = frame'lerin %80'inden fazlasinda tespit varsa suphelidir
        """
        try:
            self._window = window
            self._max_rate = max_rate
            self._history = []          # Son N frame'deki tespit sayilari
            self._is_suspicious = False # Supheli durum bayragi
        except Exception as e:
            print(f'[HATA - main.FalsePositiveFilter.__init__] {e}')
            traceback.print_exc()
            raise

    def update(self, detection_count: int) -> bool:
        """
        Yeni frame'in tespit sayisini alir, supheli durumu dondurur.

        Args:
            detection_count: Bu frame'deki toplam tespit sayisi

        Returns:
            True = supheli (cok fazla tespit), False = normal
        """
        try:
            # 1+ tespit varsa 1, yoksa 0 olarak kaydet
            self._history.append(1 if detection_count > 0 else 0)

            # Pencere boyutunu asanları at
            if len(self._history) > self._window:
                self._history.pop(0)

            # Yeterli veri yoksa henuz karar verme
            if len(self._history) < self._window // 2:
                return False

            # Tespit oranini hesapla
            rate = sum(self._history) / len(self._history)

            if rate > self._max_rate:
                if not self._is_suspicious:
                    print(f"[UYARI] Anormal tespit orani: {rate:.2f} "
                          f"(esik: {self._max_rate})")
                self._is_suspicious = True
                return True
            else:
                self._is_suspicious = False
                return False
        except Exception as e:
            print(f'[HATA - main.FalsePositiveFilter.update] {e}')
            traceback.print_exc()
            return False


# =============================================================================
# Goruntu Cizim Fonksiyonlari
# =============================================================================
def draw_telemetry(frame, telem):
    """
    Pixhawk telemetrisini ekrana yazar; ucus durumunu anlik izletir.

    Bagli degilse kirmizi uyari, bagliysa sari/yesil telemetri.

    Args:
        frame: Goruntu (numpy array)
        telem: Telemetri dict'i (mission.get_telemetry() ciktisi)
    """
    try:
        font  = cv2.FONT_HERSHEY_SIMPLEX
        color = (0, 230, 255) if telem.get("connected") else (0, 0, 255)

        # Bagli degilse buyuk uyari goster
        if not telem.get("connected"):
            cv2.putText(frame, "MAVLink: BAGLI DEGIL", (10, 90),
                        font, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            return

        # Telemetri bilgilerini satir satir yaz
        lines = [
            f"Alt : {telem['alt_rel']:.1f} m",          # Goreceli irtifa
            f"Lat : {telem['lat']:.6f}",                 # Enlem
            f"Lon : {telem['lon']:.6f}",                  # Boylam
            f"Yon : {telem['heading']:.1f} deg",          # Bas acisi
            f"Hiz : {telem['groundspeed']:.1f} m/s",     # Yer hizi
            f"Bat : %{telem['battery_pct']:.0f}",         # Batarya
            f"R/P : {telem['roll']:.1f} / {telem['pitch']:.1f}",  # Roll/Pitch
        ]
        y = 90
        for line in lines:
            cv2.putText(frame, line, (10, y), font, 0.52, color, 1, cv2.LINE_AA)
            y += 20
    except Exception as e:
        print(f'[HATA - main.draw_telemetry] {e}')
        traceback.print_exc()


def draw_mission_state(frame, state, target, error_x, error_y, loss_state=None):
    """
    Gorev durumunu ve hedefin merkeze gore hatasini goruntuye cizer.

    Eklenen: loss_state gosterimi (COAST, SEARCH, RETURN, LOST)

    Args:
        frame: Goruntu
        state: MissionState enum degeri
        target: Secili hedef (None olabilir)
        error_x: Yatay sapma
        error_y: Dikey sapma
        loss_state: TargetLossState enum degeri (opsiyonel)
    """
    try:
        font = cv2.FONT_HERSHEY_SIMPLEX
        h, w = frame.shape[:2]

        # Her gorev durumu icin farkli renk
        state_colors = {
            MissionState.IDLE:      (180, 180, 180),  # Gri
            MissionState.TRACKING:  (0,   200, 255),  # Turuncu
            MissionState.CENTERING: (0,   255, 0),    # Yesil
            MissionState.LANDING:   (0,   165, 255),  # Sari-turuncu
            MissionState.EMERGENCY: (0,   0,   255),  # Kirmizi
        }
        color = state_colors.get(state, (255, 255, 255))

        # Gorev durumunu sag ust koseye yaz
        cv2.putText(frame, f"Gorev: {state.name}", (w - 220, 30),
                    font, 0.65, color, 2, cv2.LINE_AA)

        # --- OLMAZSA OLMAZ: Hedef kaybi durumunu da goster ---
        # Operatör hangi asamada oldugunu bilmelidir
        if loss_state is not None and loss_state != TargetLossState.TRACKING:
            loss_colors = {
                TargetLossState.COAST:  (0, 220, 255),   # Turuncu - tahminle devam
                TargetLossState.SEARCH: (0, 165, 255),    # Sari - arama modu
                TargetLossState.RETURN: (0, 100, 255),    # Kirmizi-turuncu - geri donus
                TargetLossState.LOST:   (0, 0, 255),      # Kirmizi - tamamen kayip
            }
            lcolor = loss_colors.get(loss_state, (200, 200, 200))
            cv2.putText(frame, f"Kayip: {loss_state.name}", (w - 220, 75),
                        font, 0.55, lcolor, 2, cv2.LINE_AA)

        # Hedef varsa merkeze cizgi ciz ve hatanin degerlerini goster
        if target is not None:
            tcx, tcy = target.center
            cx, cy   = w // 2, h // 2
            # Hedeften merkeze yesil cizgi
            cv2.line(frame, (cx, cy), (tcx, tcy), (0, 255, 0), 1, cv2.LINE_AA)
            # Merkeze daire
            cv2.circle(frame, (cx, cy), 8, (0, 255, 0), 2)
            # Hata degerlerini yaz
            cv2.putText(frame, f"ex={error_x:.2f} ey={error_y:.2f}",
                        (w - 220, 55), font, 0.52, (0, 255, 0), 1, cv2.LINE_AA)

        # Acil durumda ekrana kirmizi cerceve
        if state == MissionState.EMERGENCY:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
    except Exception as e:
        print(f'[HATA - main.draw_mission_state] {e}')
        traceback.print_exc()


def draw_target_box(frame, target, locked):
    """
    Secili hedefin takip kutusunu cizer; kilitli hedefi yesil gosterir.

    Args:
        frame: Goruntu
        target: TrackResult nesnesi (None olabilir)
        locked: Hedef kilitli mi (bool)
    """
    try:
        if target is None:
            return
        x1, y1, x2, y2 = target.bbox
        # Kilitli = yesil, kilitli degil = turuncu
        color = (0, 255, 0) if locked else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"HEDEF #{target.track_id} {target.confidence:.2f}"
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    except Exception as e:
        print(f'[HATA - main.draw_target_box] {e}')
        traceback.print_exc()


def draw_predicted_target(frame, bbox):
    """
    Hedef kisa sure kaybolursa tahmini konumu ekranda gosterir.

    Turuncu renkle "TAHMIN" etiketi ile gosterilir.
    Operator tahminin nerede oldugunu gorur.

    Args:
        frame: Goruntu
        bbox: Tahmini kutu koordinatlari [x1,y1,x2,y2] (None olabilir)
    """
    try:
        if bbox is None:
            return
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(frame, "TAHMIN", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
    except Exception as e:
        print(f'[HATA - main.draw_predicted_target] {e}')
        traceback.print_exc()


def draw_bridge_mode(frame, is_bridge):
    """
    Kopru modu aktifse ekrana bilgi yazisi ekler.

    Args:
        frame: Goruntu
        is_bridge: Kopru modu aktif mi (bool)
    """
    try:
        if not is_bridge:
            return
        h, w = frame.shape[:2]
        cv2.putText(frame, "KOPRU MODU AKTIF", (w // 2 - 100, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    except Exception as e:
        print(f'[HATA - main.draw_bridge_mode] {e}')
        traceback.print_exc()


# =============================================================================
# Yardimci Hesaplama Fonksiyonlari
# =============================================================================
def target_area_ratio(target, frame_shape):
    """
    Hedefin goruntude kapladigi orani hesaplar; inis kararinda kullanilir.

    OLMAZSA OLMAZ: Hedef cok kucukse (uzaksa) inis baslatilmamali.
    Alan orani belirli bir esigi gecmedikce inis engellenir.

    Args:
        target: TrackResult nesnesi
        frame_shape: Goruntu boyutu (h, w, c)

    Returns:
        0.0 - 1.0 arasi alan orani
    """
    try:
        if target is None:
            return 0.0
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = target.bbox
        area = max(0, x2 - x1) * max(0, y2 - y1)
        return area / float(w * h) if w > 0 and h > 0 else 0.0
    except Exception as e:
        print(f'[HATA - main.target_area_ratio] {e}')
        traceback.print_exc()
        return 0.0


def target_near_frame_edge(target, frame_shape, margin_ratio):
    """
    Hedef kadraj kenarina yaklasti mi kontrol eder; cikmasini onlemek icindir.

    OLMAZSA OLMAZ: Hedef kadraj kenarindayken inis baslatilmamali.
    Kenardayken once hedef merkeze alinmali, sonra inis degerlendirmeli.

    Args:
        target: TrackResult nesnesi
        frame_shape: Goruntu boyutu
        margin_ratio: Kenar marjin orani (0.08 = %8)

    Returns:
        True = kenar yakininda, False = guvenli bolge
    """
    try:
        if target is None:
            return False
        h, w = frame_shape[:2]
        mx = int(w * margin_ratio)  # Yatay kenar marjini (piksel)
        my = int(h * margin_ratio)  # Dikey kenar marjini (piksel)
        x1, y1, x2, y2 = target.bbox
        # Herhangi bir kenar marjin icindeyse True
        return x1 <= mx or y1 <= my or x2 >= (w - mx) or y2 >= (h - my)
    except Exception as e:
        print(f'[HATA - main.target_near_frame_edge] {e}')
        traceback.print_exc()
        return False


# =============================================================================
# Ucus Oncesi Config Dogrulama
# =============================================================================
def validate_real_flight_config(cfg, weights, sim_mode):
    """
    Gercek ucus oncesi tehlikeli config ayarlarini engeller.

    OLMAZSA OLMAZ: Yanlis config ile ucus hayati risklidir.
    Bu fonksiyon su kontrolleri yapar:
    - Confidence ve IOU araliklari
    - Komut frekansinin pozitif olmasi
    - Coast ve landing frame degerlerinin gecerli olmasi
    - Yumusatma katsayisinin 0-1 araliginda olmasi
    - Gercek ucusta: MAVLink, model dosyasi, PID limiti, ARM kontrolu

    Args:
        cfg: Config dict'i
        weights: Model dosya yolu
        sim_mode: Simulasyon modu aktif mi

    Raises:
        RuntimeError: Gecersiz veya tehlikeli ayar tespit edilirse
    """
    try:
        # --- Genel ayar kontrolleri (sim ve gercek icin) ---
        confidence = float(get_nested(cfg, "model", "confidence", default=0.25))
        iou = float(get_nested(cfg, "model", "iou", default=0.45))
        if not 0.0 < confidence <= 1.0:
            raise RuntimeError("model.confidence 0 ile 1 arasinda olmali.")
        if not 0.0 < iou <= 1.0:
            raise RuntimeError("model.iou 0 ile 1 arasinda olmali.")
        if float(get_nested(cfg, "control", "command_rate_hz", default=10.0)) <= 0:
            raise RuntimeError("control.command_rate_hz pozitif olmali.")
        if int(get_nested(cfg, "control", "coast_frames", default=12)) < 0:
            raise RuntimeError("control.coast_frames negatif olmamali.")
        if int(get_nested(cfg, "landing", "stable_frames", default=45)) <= 0:
            raise RuntimeError("landing.stable_frames pozitif olmali.")
        if not 0.0 <= float(get_nested(cfg, "pid", "output_smoothing", default=0.35)) <= 1.0:
            raise RuntimeError("pid.output_smoothing 0 ile 1 arasinda olmali.")

        # --- Simulasyon modunda burada dur ---
        if sim_mode:
            return

        # --- Gercek ucus ek kontrolleri ---
        # MAVLink acik olmali
        mav_enabled = get_nested(cfg, "mavlink", "enabled", default=False)
        if not mav_enabled:
            raise RuntimeError("Gercek ucus icin mavlink.enabled true olmali.")

        # Velocity frame gecerli olmali
        mav_frame = str(get_nested(cfg, "mavlink", "velocity_frame", default="BODY_OFFSET_NED")).upper()
        if mav_frame not in ("BODY_OFFSET_NED", "BODY_NED", "LOCAL_NED"):
            raise RuntimeError("mavlink.velocity_frame BODY_OFFSET_NED, BODY_NED veya LOCAL_NED olmali.")

        # Model dosyasi var ve gecerli olmali
        weights_path = Path(weights)
        if not weights_path.exists():
            raise RuntimeError(f"Model dosyasi yok: {weights}")
        if weights_path.stat().st_size < 1024:
            raise RuntimeError(f"Model dosyasi bos veya eksik gorunuyor: {weights}")

        # PID limiti cok yuksek olmamali (ilk test guvenligi)
        pid_lim = float(get_nested(cfg, "pid", "output_limit", default=0.4))
        if pid_lim > 0.8:
            raise RuntimeError("Ilk gercek test icin pid.output_limit 0.8 ustunde olmamali.")

        # ARM otomatik olmamali (ilk testlerde)
        if get_nested(cfg, "mavlink", "arm_on_start", default=False):
            raise RuntimeError("Gercek testte arm_on_start false kalmali.")
    except RuntimeError:
        # RuntimeError'lari olduklari gibi yukari firsat
        raise
    except Exception as e:
        print(f'[HATA - main.validate_real_flight_config] {e}')
        traceback.print_exc()
        raise


# =============================================================================
# ANA DONGU
# =============================================================================
def run():
    """
    Tespit, takip, merkezleme, guvenli inis ve acil durum ana dongusudur.

    Bu fonksiyon programin kalbidir. Calisma sirasi:
    1. Config yukle ve dogrula
    2. Tum bilesenler olustur (detector, tracker, selector, pid, mission)
    3. Kamerayi ac
    4. Ana donguyu baslat:
       a. Frame al
       b. Kamera donma kontrolu
       c. Tespit ve takip
       d. Hedef secimi ve hata hesabi
       e. PID kontrol ve velocity komutu
       f. Kopru modu yonetimi
       g. Kademeli kayip yonetimi
       h. Inis karari
       i. Guvenlik kontrolleri
       j. Goruntuleme ve kayit
       k. Manuel komutlar
    5. Temizlik (kamera, video, baglanti kapat)
    """
    # --- Argumanlari al ---
    args = parse_args()
    cfg  = load_config(args.config)

    # =================================================================
    # Config'den tum parametreleri oku
    # get_nested() fonksiyonu guvenli erisim saglar;
    # anahtar yoksa default deger kullanilir.
    # =================================================================

    # --- Model parametreleri ---
    weights    = args.weights or get_nested(cfg, "model_drone", "weights",    default="drone_plaka_best.pt")
    if not os.path.isabs(weights):
        weights = os.path.join(BASE_DIR, weights)
    device     = args.device  or get_nested(cfg, "model_drone", "device",     default="auto")
    confidence = get_nested(cfg, "model_drone", "confidence", default=0.25)
    iou        = get_nested(cfg, "model_drone", "iou",        default=0.45)
    image_size = get_nested(cfg, "model_drone", "image_size", default=640)
    classes    = get_nested(cfg, "model_drone", "classes",    default=None)

    # --- Kamera parametreleri ---
    cam_id  = get_nested(cfg, "source_drone", "webcam_id", default=0)
    cam_w   = get_nested(cfg, "source_drone", "width",     default=1280)
    cam_h   = get_nested(cfg, "source_drone", "height",    default=720)
    cam_fps = get_nested(cfg, "source_drone", "fps",       default=30)

    # --- Tracker parametreleri ---
    track_thresh = get_nested(cfg, "tracker", "track_thresh", default=0.4)
    track_buffer = get_nested(cfg, "tracker", "track_buffer", default=90)
    match_thresh = get_nested(cfg, "tracker", "match_thresh", default=0.8)
    frame_rate   = get_nested(cfg, "tracker", "frame_rate",   default=30)
    gmc_method   = get_nested(cfg, "tracker", "gmc_method",   default="orb")

    # --- Goruntuleme parametreleri ---
    show_fps      = get_nested(cfg, "display", "show_fps",          default=True)
    show_traj     = get_nested(cfg, "display", "show_trajectories", default=True)
    traj_len      = get_nested(cfg, "display", "trajectory_length", default=40)
    show_labels   = get_nested(cfg, "display", "show_labels",       default=True)
    show_conf     = get_nested(cfg, "display", "show_confidence",   default=True)
    show_id       = get_nested(cfg, "display", "show_track_id",     default=True)
    font_scale    = get_nested(cfg, "display", "font_scale",        default=0.6)
    box_thickness = get_nested(cfg, "display", "box_thickness",     default=2)

    # --- Sanal cizgi parametreleri ---
    line_enabled     = get_nested(cfg, "virtual_line", "enabled",     default=True)
    line_orientation = get_nested(cfg, "virtual_line", "orientation", default="horizontal")
    line_pos         = get_nested(cfg, "virtual_line", "position",    default=0.5)
    line_color_cfg   = get_nested(cfg, "virtual_line", "color",       default=[0,255,255])
    line_color       = tuple(line_color_cfg)

    # --- Log parametreleri ---
    log_enabled  = get_nested(cfg, "logging", "enabled",      default=True)
    csv_path     = get_nested(cfg, "logging", "csv_path",     default="tracking_log.csv")
    log_interval = get_nested(cfg, "logging", "log_interval", default=1)

    # --- Video kayit parametreleri ---
    save_video  = get_nested(cfg, "output", "save_video",  default=True)
    output_path = get_nested(cfg, "output", "output_path", default="output.mp4")

    # --- MAVLink parametreleri ---
    mav_enabled = get_nested(cfg, "mavlink", "enabled", default=False)
    mav_port    = get_nested(cfg, "mavlink", "port",    default="/dev/ttyUSB0")
    mav_baud    = get_nested(cfg, "mavlink", "baud",    default=57600)
    mav_frame   = get_nested(cfg, "mavlink", "velocity_frame", default="BODY_OFFSET_NED")
    mav_arm     = get_nested(cfg, "mavlink", "arm_on_start", default=False)

    # --- Kontrol parametreleri ---
    center_deadband = get_nested(cfg, "control", "center_deadband", default=0.05)
    command_rate_hz = get_nested(cfg, "control", "command_rate_hz", default=10.0)
    image_x_to_right = get_nested(cfg, "control", "image_x_to_right_velocity", default=1.0)
    image_y_to_forward = get_nested(cfg, "control", "image_y_to_forward_velocity", default=1.0)
    edge_gain = get_nested(cfg, "control", "edge_recovery_gain", default=1.4)
    coast_gain = get_nested(cfg, "control", "coast_gain", default=0.35)
    coast_frames = get_nested(cfg, "control", "coast_frames", default=12)

    # --- Inis parametreleri ---
    auto_land_enabled = get_nested(cfg, "landing", "auto_land_enabled", default=True)
    landing_error = get_nested(cfg, "landing", "center_error", default=0.08)
    landing_stable_frames = get_nested(cfg, "landing", "stable_frames", default=45)
    landing_min_area = get_nested(cfg, "landing", "min_target_area_ratio", default=0.02)
    edge_margin = get_nested(cfg, "landing", "edge_margin_ratio", default=0.08)
    lost_emergency_frames = get_nested(cfg, "emergency", "target_lost_frames", default=180)

    # --- PID parametreleri ---
    pid_kp  = get_nested(cfg, "pid", "kp",           default=0.08)
    pid_ki  = get_nested(cfg, "pid", "ki",           default=0.005)
    pid_kd  = get_nested(cfg, "pid", "kd",           default=0.03)
    pid_lim = get_nested(cfg, "pid", "output_limit", default=2.0)
    pid_smooth = get_nested(cfg, "pid", "output_smoothing", default=0.35)
    pid_slew = get_nested(cfg, "pid", "slew_rate_limit", default=1.0)

    # --- Kopru parametreleri (YEN!) ---
    bridge_enabled = get_nested(cfg, "bridge", "enabled", default=False)
    bridge_coast = get_nested(cfg, "bridge", "coast_frames", default=60)
    bridge_conf_drop = get_nested(cfg, "bridge", "confidence_drop", default=0.15)
    bridge_exit_x = get_nested(cfg, "bridge", "exit_x", default=65.0)
    bridge_ent_x = get_nested(cfg, "bridge", "entrance_x", default=35.0)

    # --- Failsafe parametreleri (YEN!) ---
    camera_freeze_frames = get_nested(cfg, "failsafe", "camera_freeze_frames", default=30)
    max_fp_rate = get_nested(cfg, "failsafe", "max_false_positive_rate", default=0.8)
    search_timeout = get_nested(cfg, "failsafe", "search_timeout_frames", default=300)
    lost_action = get_nested(cfg, "failsafe", "lost_action", default="LAND")

    # --- Engel Kacinma parametreleri (YEN!) ---
    obs_enabled = get_nested(cfg, "obstacle_avoidance", "enabled", default=False)
    obs_danger_ratio = get_nested(cfg, "obstacle_avoidance", "danger_area_ratio", default=0.20)
    obs_speed_xy = get_nested(cfg, "obstacle_avoidance", "avoid_speed_xy", default=1.5)
    obs_speed_z = get_nested(cfg, "obstacle_avoidance", "avoid_speed_z", default=-1.0)


    # --- Simulasyon modu ---
    sim_mode = args.sim
    if sim_mode:
        print("[Main] SIMULASYON MODU aktif.")

    # =================================================================
    # Ucus oncesi config dogrulama
    # =================================================================
    try:
        validate_real_flight_config(cfg, weights, sim_mode)
    except RuntimeError as e:
        print(f"[HATA] Ucus oncesi kontrol basarisiz: {e}")
        sys.exit(1)

    print("  Teknofest 2026 - MOT + Mission Controller")

    # =================================================================
    # Bilesenleri olustur
    # =================================================================

    # --- Detector: YOLO model ---
    try:
        detector = Detector(weights=weights, device=device, confidence=confidence,
                            iou=iou, image_size=image_size, classes=classes)
    except Exception as e:
        print(f"[HATA] Model yuklenemedi: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- Tracker: BoT-SORT ---
    try:
        tracker = MultiObjectTracker(
            track_thresh=track_thresh, track_buffer=track_buffer,
            match_thresh=match_thresh, frame_rate=frame_rate,
            trajectory_length=traj_len, gmc_method=gmc_method,
        )
    except Exception as e:
        print(f'[HATA - main.run] Tracker olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- Visualizer: Goruntuleme ---
    try:
        visualizer = Visualizer(
            font_scale=font_scale, thickness=box_thickness,
            show_labels=show_labels, show_conf=show_conf, show_id=show_id,
        )
    except Exception as e:
        print(f'[HATA - main.run] Visualizer olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- Selector: Hedef secimi (kademeli kayip yonetimi ile) ---
    try:
        selector = TargetSelector(
            frame_w=cam_w, frame_h=cam_h,
            coast_frames=coast_frames,
            search_timeout_frames=search_timeout,
            bridge_coast_frames=bridge_coast,
        )
    except Exception as e:
        print(f'[HATA - main.run] Selector olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- PID: Merkezleme kontrolu ---
    try:
        pid = DualAxisPID(kp=pid_kp, ki=pid_ki, kd=pid_kd,
                          output_limit=pid_lim,
                          output_smoothing=pid_smooth,
                          slew_rate_limit=pid_slew)
    except Exception as e:
        print(f'[HATA - main.run] PID olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- Mission: MAVLink gorev kontrolcusu ---
    try:
        mission = MissionController(port=mav_port, baud=mav_baud, velocity_frame=mav_frame)
    except Exception as e:
        print(f'[HATA - main.run] MissionController olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- OLMAZSA OLMAZ: Kamera donma ve false positive dedektorleri ---
    try:
        freeze_detector = CameraFreezeDetector(freeze_threshold=camera_freeze_frames)
        fp_filter = FalsePositiveFilter(window=60, max_rate=max_fp_rate)
    except Exception as e:
        print(f'[HATA - main.run] Failsafe bilesenleri olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # --- Engel Kacinma Yoneticisi ---
    try:
        from obstacle_manager import ObstacleManager
        obstacle_manager = ObstacleManager(danger_area_ratio=obs_danger_ratio) if obs_enabled else None
    except Exception as e:
        print(f'[HATA - main.run] ObstacleManager olusturulamadi: {e}')
        traceback.print_exc()
        sys.exit(1)

    # =================================================================
    # MAVLink baglantisi kur
    # =================================================================
    if mav_enabled and not sim_mode:
        try:
            mission.start()

            # Heartbeat bekle - Pixhawk baglanana kadar
            if not mission.wait_until_connected(timeout=20.0):
                print("[HATA] Pixhawk heartbeat alinamadi. Gercek ucus baslatilmadi.")
                mission.stop()
                sys.exit(1)

            # GUIDED moda gec
            if not mission.set_guided_mode():
                print("[HATA] GUIDED moda gecilemedi. Gercek ucus baslatilmadi.")
                mission.stop()
                sys.exit(1)

            # ARM (eger config'de aciksa - normalde kapali olmali)
            if mav_arm and not mission.arm():
                print("[HATA] ARM komutu basarisiz. Gercek ucus baslatilmadi.")
                mission.stop()
                sys.exit(1)

            mission.set_state(MissionState.TRACKING)
        except Exception as e:
            print(f'[HATA - main.run] MAVLink baglantisi kurulamadi: {e}')
            traceback.print_exc()
            mission.stop()
            sys.exit(1)
    else:
        mission.set_state(MissionState.TRACKING)

    # =================================================================
    # Log ve FPS sayaci olustur
    # =================================================================
    fps_counter = FPSCounter(window=30)
    csv_logger  = CSVLogger(csv_path) if log_enabled else None

    # =================================================================
    # Kamerayi ac
    # =================================================================
    try:
        cap = open_usb_camera(cam_id, cam_w, cam_h, cam_fps)
    except RuntimeError as e:
        print(f"[HATA] {e}")
        mission.stop()
        sys.exit(1)

    # Video kayit degiskenleri
    writer             = None
    writer_initialized = False

    print("\n[Main] q=land+cikis  SPACE=hover  s=screenshot  e=acil_durum")
    print("[Main] b=kopru_modu_toggle\n")

    # =================================================================
    # Ana dongu degiskenleri
    # =================================================================
    frame_idx = 0
    prev_time = time.perf_counter()
    centered_frames = 0

    # =================================================================
    # ANA ISLEM DONGUSU
    # =================================================================
    try:
        while True:
            # --- 0. Frame al ---
            try:
                ret, frame = cap.read()
                if not ret:
                    print("[Main] Kamera frame alinamadi.")
                    break
            except Exception as e:
                print(f'[HATA - main.run/frame_okuma] {e}')
                traceback.print_exc()
                break

            now       = time.perf_counter()
            dt        = now - prev_time
            prev_time = now

            # ─────────────────────────────────────────────────────────
            # OLMAZSA OLMAZ #1: Kamera donma kontrolu
            # Kamera donarsa drone kor kalir ve son komutu tekrarlar.
            # Bu durumda hover yapilmalidir.
            # ─────────────────────────────────────────────────────────
            try:
                camera_frozen = freeze_detector.check(frame)
                if camera_frozen:
                    if mav_enabled and not sim_mode:
                        mission.hover()
                        mission.set_state(MissionState.TRACKING)
                    # Donmus frame'de tespit yapma, bir sonraki frame'e gec
                    frame_idx += 1
                    continue
            except Exception as e:
                print(f'[HATA - main.run/kamera_donma_kontrolu] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 1. Goruntu isleme: plaka/hedef tespiti ve takip
            # ─────────────────────────────────────────────────────────
            detections = []
            tracks = []

            try:
                detections = detector.detect(frame)
            except Exception as e:
                print(f'[HATA - main.run/tespit] {e}')
                traceback.print_exc()
                detections = []

            # ─────────────────────────────────────────────────────────
            # OLMAZSA OLMAZ: Engel Kacinma Kontrolu
            # Eger tehlikeli bir engel varsa her seyi birak ve kac
            # ─────────────────────────────────────────────────────────
            is_avoiding = False
            try:
                if obs_enabled and obstacle_manager is not None:
                    is_danger, direction = obstacle_manager.check_obstacles(detections, frame.shape)
                    if is_danger:
                        # Engel var! PID'i sifirla, takibi durdur ve kac
                        pid.reset()
                        if mav_enabled and not sim_mode:
                            mission.avoid_obstacle(direction, obs_speed_xy, obs_speed_z)
                        is_avoiding = True
            except Exception as e:
                print(f'[HATA - main.run/engel_kacinma] {e}')
                traceback.print_exc()

            # Eger engelden kaciliyorsa normal takip islemlerini es gec
            if is_avoiding:
                frame_idx += 1
                
                # Cizim icin hedefsiz bos ekran guncellemesi (yine de guvenlik onlemi)
                if visualizer and display_enabled:
                    annotated_frame = frame.copy()
                    cv2.putText(annotated_frame, f"State: {mission.state.name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    if not (writer and getattr(args, 'no_show', False)):
                        try:
                            cv2.imshow("Teknofest Tracker", annotated_frame)
                            key = cv2.waitKey(1) & 0xFF
                        except Exception:
                            pass
                
                continue

            try:
                tracks = tracker.update(detections, frame)
            except Exception as e:
                print(f'[HATA - main.run/takip] {e}')
                traceback.print_exc()
                tracks = []

            # ─────────────────────────────────────────────────────────
            # OLMAZSA OLMAZ #2: False positive kontrolu
            # Model surekli yanlis tespit yapiyorsa tespitleri yoksay
            # ─────────────────────────────────────────────────────────
            try:
                is_fp_suspicious = fp_filter.update(len(detections))
                # Supheli durumdayken ve hedef kilit yoksa, tespitleri kullanma
                if is_fp_suspicious and not selector.is_locked:
                    tracks = []
            except Exception as e:
                print(f'[HATA - main.run/false_positive_kontrolu] {e}')
                traceback.print_exc()
                is_fp_suspicious = False

            # ─────────────────────────────────────────────────────────
            # 2. Hedef secimi ve hata hesabi
            # Selector kademeli kayip yonetimini icsel olarak yapar:
            # TRACKING -> COAST -> SEARCH -> RETURN -> LOST
            # ─────────────────────────────────────────────────────────
            target = None
            error_x = 0.0
            error_y = 0.0
            area_ratio = 0.0
            near_edge = False
            predicted_bbox = None
            loss_state = TargetLossState.TRACKING

            try:
                target           = selector.select(tracks, frame.shape)
                error_x, error_y = selector.get_error(target, frame.shape)
                area_ratio       = target_area_ratio(target, frame.shape)
                near_edge        = target_near_frame_edge(target, frame.shape, edge_margin)
                predicted_bbox   = selector.predicted_bbox() if target is None else None
                loss_state       = selector.loss_state
            except Exception as e:
                print(f'[HATA - main.run/hedef_secimi] {e}')
                traceback.print_exc()

            # target_recent: Hedef gorunuyor VEYA kisa suredir coast modunda
            target_recent    = target is not None or selector.has_recent_target

            # Mission controller'a hedef durumunu bildir
            try:
                if target is not None:
                    mission.notify_frame_found()
                else:
                    mission.notify_frame_lost()
            except Exception as e:
                print(f'[HATA - main.run/mission_bildirim] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # OLMAZSA OLMAZ #3: Kopru modu yonetimi
            # Kopru bolgesinde hedef kaybedilirse genisletilmis coast
            # suresi kullanilir. Bu, kopru altindan gecen aracin
            # tekrar gorulmesini beklemek icindir.
            # ─────────────────────────────────────────────────────────
            try:
                if bridge_enabled and mission.is_bridge_mode:
                    # Kopru modundayken ve hedef kaybolursa
                    # selector'un kopru modunu aktiflestir
                    if not selector.bridge_mode:
                        selector.enter_bridge_mode()
                elif selector.bridge_mode:
                    # Kopru modu kapandiysa selector'u da kapat
                    selector.exit_bridge_mode()
            except Exception as e:
                print(f'[HATA - main.run/kopru_modu] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 3. Kontrol: hedefi kamera merkezinde tutacak hiz komutu
            # ─────────────────────────────────────────────────────────
            try:
                current_state = mission.state

                # --- OLMAZSA OLMAZ: LANDING/EMERGENCY durumunda velocity gonderme ---
                # Inis veya acil durumdayken PID komutu gondermek tehlikelidir
                if current_state in (MissionState.LANDING, MissionState.EMERGENCY):
                    centered_frames = 0
                    # Bu durumlarda hicbir kontrol komutu gonderilmez

                elif (current_state in (MissionState.TRACKING, MissionState.CENTERING)
                        and target_recent):

                    # PID ile hiz komutu hesapla
                    try:
                        vx, vy = pid.update(error_x, error_y, dt)
                    except Exception as e:
                        print(f'[HATA - main.run/pid_hesaplama] {e}')
                        traceback.print_exc()
                        vx, vy = 0.0, 0.0

                    # --- Deadband kontrolu (ONCE edge/coast'dan) ---
                    # Hata cok kucukse ilgili eksende komutu sifirla
                    # Bu, merkezdeyken gereksiz titresimi onler
                    if abs(error_x) < center_deadband:
                        vy = 0.0
                        pid.x.reset()
                    if abs(error_y) < center_deadband:
                        vx = 0.0
                        pid.y.reset()

                    # --- Inis karari ---
                    # Hedef merkezde yeterince uzun sure sabit kaldiysa inis
                    centered = (
                        target is not None and
                        abs(error_x) <= landing_error and
                        abs(error_y) <= landing_error and
                        area_ratio >= landing_min_area and
                        not near_edge
                    )
                    centered_frames = centered_frames + 1 if centered else 0

                    if auto_land_enabled and centered_frames >= landing_stable_frames:
                        print("[Main] Hedef merkezde sabit - guvenli LAND basliyor.")
                        pid.reset()
                        if mav_enabled and not sim_mode:
                            mission.hover()
                            mission.land()
                        else:
                            mission.set_state(MissionState.LANDING)
                        centered_frames = 0
                        continue

                    # --- Coast ve kenar kazanci ---
                    # Hedef yoksa (coast modunda) hizi azalt
                    # Hedef kenardaysa hizi artir (kadraji kurtarmak icin)
                    if target is None:
                        vx *= coast_gain
                        vy *= coast_gain
                    elif near_edge:
                        vx *= edge_gain
                        vy *= edge_gain

                    # --- Velocity komutu gonder ---
                    try:
                        if mav_enabled and not sim_mode:
                            # Kamera koordinati -> drone govde hizi donusumu:
                            # image_y -> vx (ileri/geri), image_x -> vy (sag/sol)
                            # Isaret config.yaml'da kamera montajina gore ayarlanir
                            mission.set_velocity(
                                vx=image_y_to_forward * vx,
                                vy=image_x_to_right * vy,
                                vz=0.0,
                                min_interval=1.0 / max(command_rate_hz, 1.0),
                            )
                    except Exception as e:
                        print(f'[HATA - main.run/velocity_komutu] {e}')
                        traceback.print_exc()

                    mission.set_state(MissionState.CENTERING)

                elif current_state == MissionState.CENTERING and not target_recent:
                    # --- Hedef tamamen kayboldu, hover yap ---
                    pid.reset()
                    centered_frames = 0
                    if mav_enabled and not sim_mode:
                        mission.hover()
                    mission.set_state(MissionState.TRACKING)

                elif target is None:
                    centered_frames = 0
            except Exception as e:
                print(f'[HATA - main.run/kontrol] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # OLMAZSA OLMAZ #4: Kademeli hedef kaybi yonetimi
            # Selector'un loss_state'ine gore ek aksiyonlar al
            # ─────────────────────────────────────────────────────────
            try:
                if loss_state == TargetLossState.SEARCH:
                    # Arama modunda: operatore bildir, arama deseni oner
                    search_info = selector.get_search_pattern()
                    if frame_idx % 90 == 0:  # Her 3 saniyede bir log bas
                        print(f"[Main] ARAMA MODU - Yon: {search_info.get('direction_deg', 0):.0f}° "
                              f"Guven: {search_info.get('confidence', 0):.2f}")

                elif loss_state == TargetLossState.RETURN:
                    # Geri donus sinyali: son bilinen konuma donme zamani
                    if frame_idx % 90 == 0:
                        print("[Main] GERI DONUS MODU - Son bilinen konuma donuluyor.")

                elif loss_state == TargetLossState.LOST:
                    # Hedef tamamen kaybedildi
                    print("[Main] HEDEF TAMAMEN KAYIP - Kilit sifirlandi.")
                    pid.reset()
                    centered_frames = 0
                    if mav_enabled and not sim_mode:
                        mission.hover()
            except Exception as e:
                print(f'[HATA - main.run/kademeli_kayip] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 4. Guvenlik: baglanti, batarya, irtifa ve hedef kaybi
            # ─────────────────────────────────────────────────────────
            try:
                if mav_enabled and not sim_mode:
                    mission.check_safety()
                    if mission.frame_lost_count >= lost_emergency_frames:
                        mission.emergency("Hedef uzun sure kayboldu")
            except Exception as e:
                print(f'[HATA - main.run/guvenlik_kontrolu] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 5. Cizimler: operatorun hedef/takip/gorev durumunu gormesi
            # ─────────────────────────────────────────────────────────
            try:
                # Trajectory izleri
                if show_traj:
                    for tr in tracks:
                        traj = tracker.trajectories.get(tr.track_id, [])
                        visualizer.draw_trajectory(frame, traj, tr.track_id)

                # Tum takip kutulari
                for tr in tracks:
                    visualizer.draw_track(frame, tr)

                # Secili hedef kutusu
                draw_target_box(frame, target, selector.is_locked)
                # Tahmini hedef kutusu (hedef kayipsa)
                draw_predicted_target(frame, predicted_bbox)
                # Kopru modu gostergesi
                draw_bridge_mode(frame, bridge_enabled and mission.is_bridge_mode)

                # Sanal cizgi (test icin)
                if line_enabled:
                    cross = tracker.check_line_crossing(
                        tracks, line_pos, line_orientation, frame.shape)
                    visualizer.draw_virtual_line(frame, line_pos, line_orientation,
                                                 cross, line_color)

                # FPS ve nesne sayisi
                fps = fps_counter.tick()
                if show_fps:
                    visualizer.draw_fps(frame, fps)
                visualizer.draw_object_count(frame, len(tracks))

                # Telemetri bilgisi
                telem = mission.get_telemetry()
                if mav_enabled:
                    draw_telemetry(frame, telem)

                # Gorev durumu ve hedef kaybi durumu
                draw_mission_state(frame, mission.state, target,
                                   error_x, error_y, loss_state)
            except Exception as e:
                print(f'[HATA - main.run/cizimler] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 6. Log: takip sonuclari ucus sonrasi analiz icin
            # ─────────────────────────────────────────────────────────
            try:
                if csv_logger and (frame_idx % log_interval == 0):
                    csv_logger.log(tracks, frame_idx)
            except Exception as e:
                print(f'[HATA - main.run/log] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 7. Goster + kaydet: canli ekran ve video kaydi
            # ─────────────────────────────────────────────────────────
            try:
                cv2.imshow("Teknofest 2026", frame)
            except Exception as e:
                print(f'[HATA - main.run/goruntu_gosterme] {e}')
                traceback.print_exc()

            try:
                if save_video and not writer_initialized:
                    writer = open_writer(cap, output_path, measured_fps=fps)
                    writer_initialized = True
                if writer:
                    writer.write(frame)
            except Exception as e:
                print(f'[HATA - main.run/video_kayit] {e}')
                traceback.print_exc()

            # ─────────────────────────────────────────────────────────
            # 8. Manuel komutlar
            # q     = LAND + cikis
            # SPACE = hover (tum kontrolleri sifirla)
            # s     = screenshot
            # e     = acil durum LAND
            # b     = kopru modu toggle
            # ─────────────────────────────────────────────────────────
            try:
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("[Main] Cikis - LAND.")
                    if mav_enabled and not sim_mode:
                        mission.land()
                    break

                elif key == ord(" "):
                    print("[Main] SPACE - Hover.")
                    pid.reset()
                    selector.reset()
                    centered_frames = 0
                    if mav_enabled and not sim_mode:
                        mission.hover()
                    mission.set_state(MissionState.TRACKING)

                elif key == ord("s"):
                    ts    = time.strftime("%Y%m%d_%H%M%S")
                    fname = f"screenshot_{ts}.jpg"
                    cv2.imwrite(fname, frame)
                    print(f"[Main] Screenshot: {fname}")

                elif key == ord("e"):
                    mission.emergency("Manuel acil durum (e tusu)")

                elif key == ord("b"):
                    # Kopru modu toggle
                    if bridge_enabled:
                        if mission.is_bridge_mode:
                            mission.exit_bridge_mode()
                            selector.exit_bridge_mode()
                            print("[Main] Kopru modu KAPANDI.")
                        else:
                            mission.enter_bridge_mode()
                            selector.enter_bridge_mode()
                            print("[Main] Kopru modu ACILDI.")
                    else:
                        print("[Main] Kopru modu config'de kapali (bridge.enabled=false).")
            except Exception as e:
                print(f'[HATA - main.run/klavye_komutlari] {e}')
                traceback.print_exc()

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C - LAND.")
        if mav_enabled and not sim_mode:
            mission.land()

    except Exception as e:
        print(f'[HATA - main.run/ana_dongu] {e}')
        traceback.print_exc()

    finally:
        # =================================================================
        # Temizlik: tum kaynaklari serbest birak
        # =================================================================
        try:
            cap.release()
        except Exception as e:
            print(f'[HATA - main.run/temizlik_kamera] {e}')
            traceback.print_exc()
        try:
            if writer:
                writer.release()
        except Exception as e:
            print(f'[HATA - main.run/temizlik_writer] {e}')
            traceback.print_exc()
        try:
            mission.stop()
        except Exception as e:
            print(f'[HATA - main.run/temizlik_mission] {e}')
            traceback.print_exc()
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            print(f'[HATA - main.run/temizlik_cv2] {e}')
            traceback.print_exc()
        print(f"\n[Main] {frame_idx} frame islendi.")
        if log_enabled:
            print(f"[Main] Log: {csv_path}")


if __name__ == "__main__":
    run()



