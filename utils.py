"""
utils.py
--------
Teknofest 2026 coklu nesne takip sistemi icin yardimci fonksiyonlar.

Bu modul sistemin destek islevlerini icerir:
- Config dosyasi okuma (YAML)
- Goruntuye cizim yardimcilari (kutu, iz, FPS, sanal cizgi)
- FPS olcum ve hesaplama
- CSV log dosyasi yonetimi
- Renk paleti (her takip ID'si icin farkli renk)

Bu fonksiyonlar ana akisi (main.py) temiz tutmak icin
ayri bir module cikarilmistir.
"""

import csv
import os
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml


# =============================================================================
# Renk Paleti
# =============================================================================
# Her takip ID'sine farkli bir renk atamak icin 20 renklik palet.
# Takip ID'si palete mod (%) islemiyle eslestirilir:
#   renk = _PALETTE[track_id % 20]
# Boylece ID degisse bile renkler tutarli ve ayirt edilebilir kalir.
# BGR formati (OpenCV'nin varsayilan renk formati).
# =============================================================================
_PALETTE = [
    (255, 56, 56),   (255, 157, 151), (255, 112, 31),  (255, 178, 29),
    (207, 210, 49),  (72, 249, 10),   (146, 204, 23),  (61, 219, 134),
    (26, 147, 52),   (0, 212, 187),   (44, 153, 168),  (0, 194, 255),
    (52, 69, 147),   (100, 115, 255), (0, 24, 236),    (132, 56, 255),
    (82, 0, 133),    (203, 56, 255),  (255, 149, 200), (255, 55, 199),
]


def get_track_color(track_id: int) -> tuple:
    """
    Takip ID'sine gore sabit bir kutu/iz rengi secer.

    Her ID ayni rengi alir (mod islemiyle). Boylece ayni hedef
    her frame'de ayni renkle gosterilir. Farkli hedefler
    birbirinden kolayca ayirt edilir.

    Args:
        track_id: BoT-SORT tarafindan atanan takip numarasi

    Returns:
        BGR renk tuple'i (B, G, R) - OpenCV formati
    """
    try:
        return _PALETTE[track_id % len(_PALETTE)]
    except Exception as e:
        print(f'[HATA - utils.get_track_color] {e}')
        traceback.print_exc()
        return (255, 255, 255)  # Hata durumunda beyaz renk dondur


# =============================================================================
# FPS Sayaci
# =============================================================================
# Hareketli ortalama (moving average) yontemiyle FPS hesaplar.
# Son N frame'in sure ortalamasi alinir, anlk dalgalanmalar yumusatilir.
# =============================================================================
class FPSCounter:
    """
    Son kare surelerinden ortalama FPS hesaplar.

    Hareketli pencere yontemi kullanilir:
    - Son 30 frame'in sureleri saklanir (deque)
    - Her tick() cagrisinda yeni sure eklenir, eski duser
    - Ortalama sure = toplam / sayi
    - FPS = 1 / ortalama_sure
    """

    def __init__(self, window: int = 30):
        """
        FPS ortalamasinda kullanilacak pencere boyutunu ayarlar.

        Args:
            window: Kac frame'in ortalamasi alinacak.
                    30 = son 30 frame'in ortalamasi.
                    Buyuk deger = daha kararli FPS gosterimi.
                    Kucuk deger = degisikliklere daha hizli tepki.
        """
        try:
            # maxlen=window: deque otomatik olarak eski degerleri atar
            self._times: deque = deque(maxlen=window)
            self._last = time.perf_counter()  # Son frame'in zamani
        except Exception as e:
            print(f'[HATA - FPSCounter.__init__] {e}')
            traceback.print_exc()
            raise

    def tick(self) -> float:
        """
        Her karede cagrilir ve anlik ortalama FPS degerini dondurur.

        Calisma mantigi:
        1. Onceki frame'den bu yana gecen sureyi hesapla
        2. Bu sureyi pencereye ekle
        3. Penceredeki surelerin ortalamasini al
        4. FPS = 1 / ortalama_sure

        Returns:
            Anlik ortalama FPS degeri (float).
            Ornek: 30.5 = saniyede 30.5 frame isleniyor.
        """
        try:
            now = time.perf_counter()
            elapsed = now - self._last  # Onceki frame'den bu yana gecen sure
            self._last = now
            self._times.append(elapsed)  # Yeni frame suresini pencereye ekle

            # Pencere bossa (ilk cagri) sifir don
            if not self._times:
                return 0.0

            # Ortalama frame suresi
            avg = sum(self._times) / len(self._times)
            # FPS = 1 / ortalama_sure (sifira bolme korumasi)
            return 1.0 / avg if avg > 1e-9 else 0.0
        except Exception as e:
            print(f'[HATA - FPSCounter.tick] {e}')
            traceback.print_exc()
            return 0.0


# =============================================================================
# Gorsel Cizim Yardimcisi (Visualizer)
# =============================================================================
# Canli goruntuye takip kutulari, etiketler, izler, FPS ve
# nesne sayisi cizen sinif. OpenCV cizim fonksiyonlarini kullanir.
# =============================================================================
class Visualizer:
    """
    Takip kutulari, izler, FPS ve gorev yardimci cizimlerini yapar.

    Bu sinif main.py ana dongusu icinde kullanilir.
    Her frame'de:
    1. Tum takip sonuclarinin kutulari cizilir
    2. Hedef izleri (trajectory) gosterilir
    3. FPS ve nesne sayisi yazilir
    4. Sanal cizgi (test icin) cizilir
    """

    def __init__(self, font_scale=0.6, thickness=2,
                 show_labels=True, show_conf=True, show_id=True):
        """
        Ekrana cizilecek yazi, kutu ve etiket ayarlarini hazirlar.

        Args:
            font_scale: Yazi boyutu carpani (0.6 = orta boy)
            thickness: Kutu ve yazi kalinligi (piksel)
            show_labels: Sinif adi gosterilsin mi (araba, plaka vb.)
            show_conf: Guven skoru gosterilsin mi (0.85 vb.)
            show_id: Takip ID'si gosterilsin mi (#1, #2 vb.)
        """
        try:
            self.font_scale = font_scale
            self.thickness = thickness
            self.show_labels = show_labels
            self.show_conf = show_conf
            self.show_id = show_id
            self.font = cv2.FONT_HERSHEY_SIMPLEX  # OpenCV varsayilan yazi fontu
        except Exception as e:
            print(f'[HATA - Visualizer.__init__] {e}')
            traceback.print_exc()
            raise

    def draw_track(self, frame, track_result) -> None:
        """
        Tek bir takip sonucunun kutusunu ve etiketini goruntuye cizer.

        Cizim icerigi:
        - Renkli dikdortgen kutu (bbox)
        - Kutunun ustune etiket (#ID sinif_adi 0.85)
        - Renk, track_id'ye gore paletten secilir

        Args:
            frame: OpenCV goruntusu (numpy array, BGR)
            track_result: TrackResult nesnesi (bbox, track_id, class_name, confidence)
        """
        try:
            # Kutu koordinatlarini al
            x1, y1, x2, y2 = track_result.bbox
            # Track ID'ye gore renk sec (her ID ayni rengi alir)
            color = get_track_color(track_result.track_id)
            # Dikdortgen kutu ciz
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)

            # Etiket metnini olustur (config'e gore ID, sinif, guven)
            parts = []
            if self.show_id:
                parts.append(f"#{track_result.track_id}")
            if self.show_labels:
                parts.append(track_result.class_name)
            if self.show_conf:
                parts.append(f"{track_result.confidence:.2f}")
            label = " ".join(parts)

            # Etiket varsa kutunun ustune ciz
            if label:
                self._draw_label(frame, label, x1, y1, color)
        except Exception as e:
            print(f'[HATA - Visualizer.draw_track] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin

    def _draw_label(self, frame, text, x, y, color) -> None:
        """
        Takip kutusunun ustune okunabilir etiket arka plani ve yazisi cizer.

        Nasil calisir:
        1. Metin boyutu olculur (getTextSize)
        2. Metnin arkasina renkli dikdortgen cizilir (okunurluk icin)
        3. Beyaz yazi yazilir

        Args:
            frame: Goruntu
            text: Yazilacak metin
            x, y: Kutunun sol ust kosesi
            color: Arka plan rengi (kutu rengiyle ayni)
        """
        try:
            # Metin boyutunu olc (genislik, yukseklik)
            (tw, th), _ = cv2.getTextSize(text, self.font, self.font_scale, self.thickness)
            pad = 4  # Metin etrafindaki bosluk (piksel)
            top = max(y - th - 2 * pad, 0)  # Ust kenar (ekran disina cikmamasi icin max 0)
            # Arka plan dikdortgeni (dolu, renkli)
            cv2.rectangle(frame, (x, top), (x + tw + 2 * pad, top + th + 2 * pad), color, cv2.FILLED)
            # Beyaz metin yaz
            cv2.putText(frame, text, (x + pad, top + th + pad),
                        self.font, self.font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        except Exception as e:
            print(f'[HATA - Visualizer._draw_label] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin

    def draw_trajectory(self, frame, points, track_id) -> None:
        """
        Hedefin gecmis merkez noktalarindan hareket izini cizer.

        Son N frame'deki merkez pozisyonlari birlestirilir.
        Eski noktalar soluk, yeni noktalar parlak cizilir (fade efekti).
        Bu iz, hedefin hareket yonunu gormek icin cok faydalidir.

        Args:
            frame: Goruntu
            points: Merkez koordinatlari listesi [(x,y), (x,y), ...]
            track_id: Takip ID'si (renk secimi icin)
        """
        try:
            # En az 2 nokta yoksa cizgi cizilemez
            if len(points) < 2:
                return

            color = get_track_color(track_id)
            n = len(points)

            # Her noktadan bir sonrakine cizgi ciz
            for i in range(1, n):
                # alpha: 0.0 (en eski) -> 1.0 (en yeni) - fade efekti
                alpha = i / n
                # Kalinlik da alpha ile artar (eski ince, yeni kalin)
                thick = max(1, int(self.thickness * alpha))
                # Renk de alpha ile solar (eski soluk, yeni parlak)
                faded = tuple(int(c * alpha) for c in color)
                cv2.line(frame, points[i - 1], points[i], faded, thick, cv2.LINE_AA)
        except Exception as e:
            print(f'[HATA - Visualizer.draw_trajectory] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin

    def draw_fps(self, frame, fps) -> None:
        """
        Canli goruntu uzerine FPS bilgisini yazar.

        Sol ust kosede yesil renkte gosterilir.
        FPS dususu performans sorununa isaret eder.

        Args:
            frame: Goruntu
            fps: Hesaplanan FPS degeri
        """
        try:
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        self.font, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        except Exception as e:
            print(f'[HATA - Visualizer.draw_fps] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin

    def draw_virtual_line(self, frame, line_pos, orientation, count, color=(0, 255, 255)) -> None:
        """
        Test/analiz icin sanal cizgiyi ve gecis sayisini cizer.

        Sanal cizgi, hedeflerin belirli bir siniri gecip gecmedigini
        kontrol etmek icin kullanilir. Yarismada sayma islevi icin onemli.

        Args:
            frame: Goruntu
            line_pos: Cizgi pozisyonu (0.0-1.0 arasi, 0.5 = ortada)
            orientation: 'horizontal' (yatay) veya 'vertical' (dikey)
            count: Gecis sayisi
            color: Cizgi rengi (BGR)
        """
        try:
            h, w = frame.shape[:2]
            if orientation == "horizontal":
                # Yatay cizgi: ekranin belirtilen yuksekliginde
                y = int(line_pos * h)
                cv2.line(frame, (0, y), (w, y), color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Line crossings: {count}", (10, y - 8),
                            self.font, 0.65, color, 2, cv2.LINE_AA)
            else:
                # Dikey cizgi: ekranin belirtilen genisliginde
                x = int(line_pos * w)
                cv2.line(frame, (x, 0), (x, h), color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Line crossings: {count}", (x + 6, 40),
                            self.font, 0.65, color, 2, cv2.LINE_AA)
        except Exception as e:
            print(f'[HATA - Visualizer.draw_virtual_line] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin

    def draw_object_count(self, frame, count) -> None:
        """
        Ekrana aktif takip edilen hedef sayisini yazar.

        Sol ust kosede FPS'in altinda sari renkte gosterilir.

        Args:
            frame: Goruntu
            count: Takip edilen nesne sayisi
        """
        try:
            cv2.putText(frame, f"Objects: {count}", (10, 60),
                        self.font, 0.9, (255, 200, 0), 2, cv2.LINE_AA)
        except Exception as e:
            print(f'[HATA - Visualizer.draw_object_count] {e}')
            traceback.print_exc()
            # Cizim hatasi programi durdurmasin


# =============================================================================
# CSV Log Kaydedici
# =============================================================================
# Her frame'deki takip sonuclarini CSV dosyasina kaydeder.
# Ucus sonrasi analiz, performans degerlendirme ve hata ayiklama
# icin kullanilir. Excel veya Python ile acilabilir.
#
# CSV formati:
# frame, timestamp, track_id, class_name, confidence, x1, y1, x2, y2, center_x, center_y
# =============================================================================
class CSVLogger:
    """
    Takip sonuclarini CSV dosyasina kaydeder.

    Her frame icin yazilan bilgiler:
    - frame: Kare numarasi
    - timestamp: Zaman damgasi
    - track_id: Takip ID'si
    - class_name: Tespit edilen sinif (araba, plaka vb.)
    - confidence: Guven skoru (0.0-1.0)
    - x1, y1, x2, y2: Kutu koordinatlari
    - center_x, center_y: Kutu merkezi
    """

    # CSV baslik satiri
    HEADER = ["frame", "timestamp", "track_id", "class_name", "confidence",
              "x1", "y1", "x2", "y2", "center_x", "center_y"]

    def __init__(self, path: str):
        """
        CSV log dosyasini olusturur ve baslik satirini yazar.

        Eger dosya zaten varsa, uzerine yazilir (yeni ucus, yeni log).
        Her program baslatildiginda temiz bir log dosyasi olusur.

        Args:
            path: CSV dosya yolu (ornek: 'tracking_log.csv')
        """
        try:
            self.path = path
            # Dosyayi "w" modunda ac (varsa sil, yoksa olustur)
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.HEADER)
            print(f"[CSVLogger] Logging to: {os.path.abspath(self.path)}")
        except Exception as e:
            print(f'[HATA - CSVLogger.__init__] {e}')
            traceback.print_exc()
            raise

    def log(self, tracks, frame_idx) -> None:
        """
        O anki frame'deki tum takipleri CSV dosyasina ekler.

        "a" (append) modunda acilir, mevcut verilere eklenir.
        Her takip sonucu icin bir satir yazilir.
        Bos frame'lerde (tracks=[]) hicbir sey yazilmaz.

        Args:
            tracks: TrackResult listesi (tracker.update() ciktisi)
            frame_idx: Kare numarasi (0'dan baslayan sayac)
        """
        try:
            # Zaman damgasi (insan tarafindan okunabilir format)
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(self.path, "a", newline="") as f:
                writer = csv.writer(f)
                for tr in tracks:
                    cx, cy = tr.center
                    # Her takip sonucu icin bir satir yaz
                    writer.writerow([frame_idx, ts, tr.track_id, tr.class_name,
                                      f"{tr.confidence:.4f}", *tr.bbox, cx, cy])
        except Exception as e:
            print(f'[HATA - CSVLogger.log] {e}')
            traceback.print_exc()
            # Log hatasi programi durdurmasin


# =============================================================================
# YAML Config Yukleyici
# =============================================================================
# config.yaml dosyasini okur ve Python dict olarak dondurur.
# Dosya yoksa bos dict dondurur (varsayilan degerler kullanilir).
# =============================================================================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def load_config(path: str = None) -> dict:
    if path is None:
        path = os.path.join(BASE_DIR, "config.yaml")
    """
    YAML config dosyasini okur; yoksa bos ayarlarla devam eder.

    Config dosyasi tum sistem parametrelerini icerir:
    - Kamera ayarlari (cozunurluk, FPS)
    - Model ayarlari (dosya yolu, confidence esigi)
    - PID kazanclari
    - MAVLink baglanti bilgisi
    - Inis ve acil durum parametreleri
    - Kopru ve tarama ayarlari

    Args:
        path: Config dosya yolu (varsayilan: 'config.yaml')

    Returns:
        Config dict'i. Dosya yoksa bos dict {}.
    """
    try:
        config_path = Path(path)
        # Dosya yoksa uyari ver ve bos dict don
        if not config_path.exists():
            print(f"[Config] '{path}' not found - using built-in defaults.")
            return {}

        # YAML dosyasini oku (UTF-8 BOM destekli)
        with open(config_path, "r", encoding="utf-8-sig") as f:
            cfg = yaml.safe_load(f)

        print(f"[Config] Loaded: {config_path.resolve()}")
        # safe_load None donebilir (bos dosya), bu durumda bos dict don
        return cfg or {}
    except Exception as e:
        print(f'[HATA - utils.load_config] {e}')
        traceback.print_exc()
        raise


def get_nested(cfg: dict, *keys, default=None):
    """
    Ic ice config alanlarini guvenli okur; yoksa default dondurur.

    Ornek kullanim:
        get_nested(cfg, 'mavlink', 'port', default='/dev/ttyUSB0')
        -> cfg['mavlink']['port'] varsa deger, yoksa '/dev/ttyUSB0'

    Bu fonksiyon KeyError veya TypeError firlatmaz.
    Herhangi bir seviyede anahtar bulunamazsa default doner.

    Args:
        cfg: Config dict'i (load_config() ciktisi)
        *keys: Ic ice anahtarlar (ornek: 'mavlink', 'port')
        default: Anahtar bulunamazsa donecek deger

    Returns:
        Bulunan deger veya default
    """
    try:
        node = cfg
        for k in keys:
            # Mevcut seviye dict degilse, daha fazla anahtar aranamaz
            if not isinstance(node, dict):
                return default
            node = node.get(k, None)
            # Anahtar bulunamadiysa default don
            if node is None:
                return default
        return node
    except Exception as e:
        print(f'[HATA - utils.get_nested] {e}')
        traceback.print_exc()
        return default
