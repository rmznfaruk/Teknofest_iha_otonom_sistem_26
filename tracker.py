"""
tracker.py
----------
Teknofest 2026 - BoT-SORT MOT (v3)

Tespit edilen hedefleri takip etme.

Maksimum performans ayarlari:
  - track_buffer arttirildi
  - Kalman predict adimi guclendirildi
  - sparseOptFlow: sabit kamera icin (webcam test)
  - orb: hareketli kamera icin (drone)

--- BoT-SORT Nedir ve Neden Secildi? ---
BoT-SORT (Bag of Tricks for SORT), coklu nesne takip (MOT - Multiple Object
Tracking) icin gelistirilmis ileri seviye bir algoritmadır. Temel SORT
algoritmasinin ustune su ozellikleri ekler:

  1. Kalman Filtresi ile hareket tahmini (nesne nereye gidecek?)
  2. GMC (Global Motion Compensation) ile kamera hareketi telafisi
     - sparseOptFlow: Sabit kamerada (webcam testi) optik akis kullanir
     - orb: Hareketli kamerada (drone) ORB ozellik eslesmesi kullanir
  3. IoU + goruntu benzerligine dayali eslesme (association)
  4. Kayip nesneleri belirli sure hafizada tutma (track_buffer)

BoT-SORT secilmesinin nedenleri:
  - Ultralytics kutuphanesiyle entegre calisir (ek bagimlilk yok)
  - Drone kamera hareketine karsi dayanikli (GMC sayesinde)
  - Gercek zamanli calismaya uygun hiz
  - Teknofest senaryolarinda (plaka/arac takibi) yuksek dogruluk
"""

# --- Gerekli kutuphaneler ---
import numpy as np                  # Goruntu dizileri (frame) icin
import torch                         # Tensor islemleri ve GPU destegi
import os                            # Ortam degiskenleri icin
import traceback                     # Hata ayiklama icin detayli stack trace
from collections import defaultdict  # Varsayilan degerli sozluk (trajectories, counters)
from pathlib import Path             # Dosya yolu islemleri

# --- Ultralytics YOLO yapilandirma dizini ---
# Detector modulu ile ayni mantik: YOLO config dosyalarini proje icinde tut
_YOLO_CONFIG_DIR = Path(".ultralytics").resolve()
_YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CONFIG_DIR))

# --- Ultralytics BoT-SORT ve yardimci siniflar ---
# BOTSORT      : Ana takip algoritmasi sinifi
# IterableSimpleNamespace : Parametre nesnesi olusturmak icin (argparse yerine)
# Boxes        : YOLO tespit sonuclarini BoT-SORT'a iletmek icin sarmalayici
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.engine.results import Boxes


class TrackResult:
    """
    Tek bir takip sonucunu; kutu, ID, sinif ve merkez bilgisiyle saklar.

    Bu sinif, BoT-SORT'un dondurdugu ham takip verisini kullanimi kolay
    bir nesneye donusturur. Diger moduller (visualizer, PID, CSV logger)
    bu nesne uzerinden takip bilgilerine erisir.

    Alanlar (Fields):
        track_id   : Benzersiz takip numarasi (int). BoT-SORT tarafindan atanir.
                     Ayni nesne farkli karelerde ayni ID'yi korur.
        bbox       : [x1, y1, x2, y2] sinir kutusu koordinatlari (piksel).
                     Sol-ust ve sag-alt kose noktalari.
        confidence : Tespit guven skoru (0.0 - 1.0). Modelin bu nesneye
                     ne kadar emin oldugunu gosterir.
        class_id   : Sinif numarasi (int). Model egitimindeki sinif indeksi.
        class_name : Sinif adi (str). Ornegin "plaka", "arac".
        center     : (cx, cy) kutu merkez noktasi (tuple). PID kontrolcu
                     ve trajectory cizimi icin hesaplanir.
    """

    # __slots__ bellek optimizasyonu: Python her instance icin __dict__
    # olusturmak yerine sabit alan listesi kullanir. Binlerce TrackResult
    # nesnesi olusturulabilecegi icin bellek tasarrufu saglar.
    __slots__ = ("track_id", "bbox", "confidence", "class_id", "class_name", "center")

    def __init__(self, track_id, bbox, confidence, class_id, class_name):
        """
        Takip sonucunun temel bilgilerini ve kutu merkezini hesaplar.

        Args:
            track_id   : BoT-SORT tarafindan atanan benzersiz takip ID'si
            bbox       : [x1, y1, x2, y2] sinir kutusu koordinatlari
            confidence : Tespit guven skoru
            class_id   : Sinif numarasi
            class_name : Sinif adi
        """
        try:
            self.track_id  = track_id     # Takip kimlik numarasi
            self.bbox      = bbox          # Sinir kutusu [x1, y1, x2, y2]
            self.confidence = confidence   # Guven skoru
            self.class_id  = class_id      # Sinif ID
            self.class_name = class_name   # Sinif adi

            # --- Kutu merkez noktasi hesaplama ---
            # PID kontrolcu hedefin kamera merkezinden ne kadar saptigini
            # bu merkez noktasindan hesaplar. Ayrica trajectory cizimi
            # icin de bu nokta kullanilir.
            # (x1+x2)/2 = yatay merkez, (y1+y2)/2 = dikey merkez
            cx = (bbox[0] + bbox[2]) // 2  # Yatay merkez (tam sayi bolme)
            cy = (bbox[1] + bbox[3]) // 2  # Dikey merkez (tam sayi bolme)
            self.center = (cx, cy)          # Merkez noktasi tuple olarak sakla

        except Exception as e:
            print(f"[HATA - TrackResult.__init__] {e}")
            traceback.print_exc()
            raise


class MultiObjectTracker:
    """
    YOLO tespitlerini BoT-SORT ile takip ID'lerine baglar.

    Bu sinif sudur:
      1. Her karede gelen tespitleri BoT-SORT'a verir
      2. BoT-SORT nesneleri kareler arasinda eslestirir ve ID atar
      3. Her hedefin hareket izini (trajectory) hafizada tutar
      4. Uzun sure gorunmeyen hedeflerin hafizasini temizler
      5. Sanal cizgi gecisi sayma ozelligi sunar (test/analiz icin)
    """

    def __init__(
        self,
        track_thresh: float = 0.25,
        track_buffer: int   = 180,
        match_thresh: float = 0.5,
        frame_rate:   int   = 30,
        trajectory_length: int = 50,
        gmc_method:   str   = "sparseOptFlow",
    ):
        """
        BoT-SORT takip ayarlarini ve takip hafizasini hazirlar.

        Parametreler:
            track_thresh     : Yeni takip baslatmak icin minimum guven esigi.
                               Bu degerin altindaki tespitler yeni ID almaz.
            track_buffer     : Kayip nesneyi hafizada tutma suresi (kare sayisi).
                               180 = 30 FPS'de 6 saniye. Nesne bu sure icinde
                               tekrar gorunurse ayni ID'yi geri alir.
                               Yuksek deger = uzun hatira ama daha fazla bellek.
            match_thresh     : Eslesme icin IoU esigi. Dusuk deger daha katı
                               eslesme = daha az ID degisimi ama kayip riski artar.
            frame_rate       : Video kare hizi (FPS). Kalman filtresi hareket
                               tahmininde bu degeri kullanir.
            trajectory_length: Her hedef icin hafizada tutulacak maksimum
                               merkez noktasi sayisi. Ekranda hareket izi
                               cizmek icin kullanilir.
            gmc_method       : Kamera hareketi telafi yontemi:
                               - "sparseOptFlow" : Seyrek optik akis (sabit kamera)
                               - "orb"           : ORB ozellik eslesmesi (drone)
                               - "none"          : Telafi yok
        """
        try:
            # --- BoT-SORT parametreleri ---
            # IterableSimpleNamespace, argparse.Namespace benzeri bir nesne olusturur.
            # BoT-SORT bu nesne uzerinden parametrelere erisir.
            args = IterableSimpleNamespace(
                track_high_thresh = track_thresh,   # Yuksek guvenli tespit esigi
                track_low_thresh  = 0.05,           # Dusuk guvenli tespit esigi (ikinci eslesme turu icin)
                new_track_thresh  = track_thresh,   # Yeni ID olusturma esigi
                track_buffer      = track_buffer,   # Kayip nesne hafiza suresi (kare)
                match_thresh      = match_thresh,   # IoU eslesme esigi
                fuse_score        = True,           # Guven skorunu IoU ile birlestir (daha iyi eslesme)
                gmc_method        = gmc_method,     # Kamera hareketi telafi yontemi
                proximity_thresh  = 0.5,            # Yakinlik esigi (eslesme oncesi on filtreleme)
                appearance_thresh = 0.25,           # Goruntu benzerlik esigi (ReID kapaliyken etkisiz)
                with_reid         = False,          # Re-identification kapali (hiz icin)
            )

            # --- BoT-SORT takipci nesnesi ---
            # frame_rate, Kalman filtresinin hareket modelini ayarlamak icin kullanilir.
            self.bot_sort = BOTSORT(args, frame_rate=frame_rate)

            # --- Trajectory (hareket izi) ayarlari ---
            self.trajectory_length = trajectory_length  # Maksimum iz uzunlugu

            # --- Takip hafizasi sozlukleri ---
            # trajectories         : {track_id: [(cx,cy), ...]} - Her hedefin merkez noktasi gecmisi
            # _frames_since_seen   : {track_id: int} - Hedefin kac karedir gorulmedigi
            # _last_side           : {track_id: str} - Cizgi gecisi icin son konum ("above"/"below" vs.)
            self.trajectories: dict[int, list] = defaultdict(list)
            self._frames_since_seen: dict[int, int] = defaultdict(int)
            self._last_side: dict[int, str] = {}

            # --- Cizgi gecis sayaci ---
            # check_line_crossing() her cagirildiginda guncellenir
            self.line_cross_count: int = 0

        except Exception as e:
            print(f"[HATA - MultiObjectTracker.__init__] {e}")
            traceback.print_exc()
            raise

    def update(self, detections: list[dict], frame: np.ndarray) -> list[TrackResult]:
        """
        Yeni tespitleri takip sistemine verir ve aktif hedefleri dondurur.

        Her video karesinde cagirilir. Isleyis:
          1. Tespitler BoT-SORT formatina donusturulur
          2. BoT-SORT eslesme ve ID atama yapar
          3. Aktif takipler TrackResult listesine donusturulur
          4. Trajectory guncellenir
          5. Gorulmeyen hedeflerin sayaci arttirilir
          6. Eski hedefler temizlenir

        Args:
            detections : Detector.detect() ciktisi - sozluk listesi
            frame      : Mevcut video karesi (numpy array, BGR)

        Returns:
            list[TrackResult]: Aktif takip edilen hedeflerin listesi
        """
        try:
            # Goruntu boyutlari - kutu koordinatlarini sinirlamak icin gerekli
            h, w = frame.shape[:2]  # frame.shape = (yukseklik, genislik, kanal)

            # --- Tespit yoksa bos guncelleme ---
            # Hicbir nesne tespit edilmedigi karelerde bile BoT-SORT'a bilgi
            # vermemiz gerekir. Cunku Kalman filtresi her karede predict adimi
            # atar (nesnelerin tahmini konumlarini gunceller). Eger bos kareyi
            # atlasakk, Kalman tahminleri bozulur ve nesne tekrar gorununde
            # ID eslesmesi basarisiz olabilir.
            # Bu yuzden (0, 6) boyutunda BOS bir tensor gonderiyoruz.
            # 6 sutun = [x1, y1, x2, y2, confidence, class_id]
            if not detections:
                empty = torch.empty((0, 6), dtype=torch.float32)  # 0 satir, 6 sutun
                self.bot_sort.update(Boxes(empty, (h, w)), img=frame)

                # Tum takip edilen hedeflerin "gorulmeme" sayacini artir
                for tid in list(self._frames_since_seen):
                    self._frames_since_seen[tid] += 1

                # Cok uzun suredir gorulmeyen hedefleri temizle
                self._cleanup_stale()
                return []  # Bu karede aktif takip yok

            # --- Tespitleri tensor formatina donustur ---
            # BoT-SORT, tespitleri PyTorch tensoru olarak bekler.
            # Her satir: [x1, y1, x2, y2, confidence, class_id]
            # Boxes() sarmalayicisi bu tensoru BoT-SORT'un anlayacagi formata cevirir.
            det_tensor = torch.tensor([
                [d["bbox"][0], d["bbox"][1], d["bbox"][2], d["bbox"][3],
                 d["confidence"], d["class_id"]]
                for d in detections
            ], dtype=torch.float32)

            # --- BoT-SORT guncelleme ---
            # Bu cagri sunlari yapar:
            #   1. Kalman filtresi ile mevcut takiplerin tahmini konumlarini hesaplar
            #   2. GMC ile kamera hareketini telafi eder
            #   3. IoU + skor fusyonu ile tespitleri mevcut takiplere eslestirir
            #   4. Eslesmeyen tespitlere yeni ID atar
            #   5. Eslesmeyen eski takipleri "kayip" olarak isaretler
            # Donus: aktif takiplerin listesi (her biri [x1,y1,x2,y2,id,conf,cls] dizisi)
            online_tracks = self.bot_sort.update(Boxes(det_tensor, (h, w)), img=frame)

            # --- Sonuclari TrackResult nesnelerine donustur ---
            results: list[TrackResult] = []
            active_ids: set[int] = set()  # Bu karede gorulen takip ID'leri

            for track in online_tracks:
                # Kutu koordinatlarini goruntu sinirlari icinde tut
                # max(0, ...) : Negatif koordinat olamaz
                # min(w-1, ...) / min(h-1, ...) : Goruntu disina tasamaz
                x1 = max(0,     int(track[0]))   # Sol kenar
                y1 = max(0,     int(track[1]))   # Ust kenar
                x2 = min(w - 1, int(track[2]))   # Sag kenar
                y2 = min(h - 1, int(track[3]))   # Alt kenar

                tid    = int(track[4])    # Takip ID'si (BoT-SORT tarafindan atanir)
                conf   = float(track[5])  # Guven skoru
                cls_id = int(track[6])    # Sinif ID'si

                # Sinif adini orijinal tespit listesinden bul
                cls_name = self._find_class_name(detections, cls_id)

                # TrackResult nesnesi olustur (merkez noktasi otomatik hesaplanir)
                tr = TrackResult(tid, [x1, y1, x2, y2], conf, cls_id, cls_name)
                results.append(tr)
                active_ids.add(tid)  # Bu ID aktif olarak isaretle

                # --- Trajectory (hareket izi) guncelleme ---
                # Her hedefin merkez noktasi gecmisi saklanir.
                # Bu veri gorsellestime (iz cizimi) ve analiz icin kullanilir.
                traj = self.trajectories[tid]
                traj.append(tr.center)  # Yeni merkez noktasini ekle

                # Trajectory uzunlugunu sinirla (bellek tasarrufu)
                # FIFO mantigi: en eski nokta cikarilir, en yenisi eklenir
                if len(traj) > self.trajectory_length:
                    traj.pop(0)  # En eski noktayi kaldir

                # Bu hedef bu karede goruldu, sayaci sifirla
                self._frames_since_seen[tid] = 0

            # --- Gorulmeyen hedeflerin sayacini artir ---
            # Bu karede aktif olmayan ama hafizada olan hedefler icin
            # gorulmeme sayacini 1 artir
            for tid in list(self._frames_since_seen):
                if tid not in active_ids:
                    self._frames_since_seen[tid] += 1

            # --- Eski hedefleri temizle ---
            self._cleanup_stale()
            return results

        except Exception as e:
            print(f"[HATA - MultiObjectTracker.update] {e}")
            traceback.print_exc()
            return []

    def _cleanup_stale(self, max_missing: int = 180) -> None:
        """
        Uzun sure gorulmeyen takip hafizalarini temizler.

        Neden gerekli?
          - Sahneyi terk eden nesnelerin trajectory ve durum verileri
            bellekte kalir ve gereksiz yer kaplar.
          - max_missing = 180 kare = 30 FPS'de 6 saniye.
          - Bu sureden uzun suredir gorulmeyen nesneler "kesinlikle gitti"
            kabul edilir ve tum verileri silinir.

        Not: track_buffer (BoT-SORT icindeki) ve max_missing farklidir.
          - track_buffer: BoT-SORT'un Kalman tahminini surdurmesi icin
          - max_missing: Bizim trajectory ve metadata'yi temizlememiz icin
          Genellikle ikisi ayni degere ayarlanir.

        Args:
            max_missing : Maksimum gorulmeme suresi (kare sayisi)
        """
        try:
            # max_missing'e ulasan veya asan hedefleri bul
            stale = [tid for tid, c in self._frames_since_seen.items() if c >= max_missing]

            for tid in stale:
                # Trajectory verisini sil (hareket izi)
                self.trajectories.pop(tid, None)
                # Cizgi gecisi icin son konum bilgisini sil
                self._last_side.pop(tid, None)
                # Gorulmeme sayacini sil
                del self._frames_since_seen[tid]

        except Exception as e:
            print(f"[HATA - MultiObjectTracker._cleanup_stale] {e}")
            traceback.print_exc()

    def check_line_crossing(self, tracks, line_pos, orientation, frame_shape) -> int:
        """
        Sanal cizgi gecislerini sayar; test ve analiz icin kullanilir.

        Bu fonksiyon, goruntunun belirli bir noktasina yatay veya dikey
        bir sanal cizgi koyar. Takip edilen nesnelerin bu cizgiyi gecip
        gecmedigi kontrol edilir. Gecis tespit edildiginde sayac artar.

        Kullanim alani:
          - Teknofest gorevlerinde belirli bir bolgeden gecen nesne sayimi
          - Trafik analizi (arac sayma)
          - Test sirasinda takip dogrulugunu degerlendir

        Nasil calisir?
          1. Her hedefin merkez noktasinin cizginin hangi tarafinda
             oldugu belirlenir (above/below veya left/right)
          2. Onceki karede farkli taraftaysa = cizgi gecildi
          3. line_cross_count artirilir

        Args:
            tracks       : TrackResult listesi (aktif takipler)
            line_pos     : Cizgi konumu (0.0 - 1.0 normalize). 0.5 = ortada.
            orientation  : "horizontal" (yatay) veya "vertical" (dikey)
            frame_shape  : Goruntu boyutlari (h, w, ...) - piksel hesabi icin

        Returns:
            int: Toplam cizgi gecis sayisi (kumulatif)
        """
        try:
            h, w = frame_shape[:2]  # Goruntu boyutlari

            for tr in tracks:
                cx, cy = tr.center  # Hedefin merkez noktasi

                # Hedefin cizgiye gore konumunu belirle
                if orientation == "horizontal":
                    # Yatay cizgi: merkez noktasi cizginin ustunde mi altinda mi?
                    side = "above" if cy < int(line_pos * h) else "below"
                else:
                    # Dikey cizgi: merkez noktasi cizginin solunda mi saginda mi?
                    side = "left" if cx < int(line_pos * w) else "right"

                # Onceki karedeki konumu kontrol et
                prev = self._last_side.get(tr.track_id)

                # Eger onceki konum vardi VE degisti = cizgi gecildi
                if prev is not None and prev != side:
                    self.line_cross_count += 1

                # Mevcut konumu kaydet (sonraki kare icin karsilastirma)
                self._last_side[tr.track_id] = side

            return self.line_cross_count

        except Exception as e:
            print(f"[HATA - MultiObjectTracker.check_line_crossing] {e}")
            traceback.print_exc()
            return self.line_cross_count

    @staticmethod
    def _find_class_name(detections, cls_id) -> str:
        """
        Tespit listesinden sinif ID'sine karsilik gelen adi bulur.

        BoT-SORT'un dondurdugu track verisinde sinif adi yoktur, sadece
        sinif ID'si vardir. Bu metod orijinal tespit listesinde ayni
        sinif ID'sine sahip ilk tespiti bularak sinif adini dondurur.

        Args:
            detections : Detector.detect() ciktisi (sozluk listesi)
            cls_id     : Aranan sinif ID'si

        Returns:
            str: Sinif adi veya bulunamazsa "cls_X" formatinda yedek isim
        """
        try:
            for d in detections:
                if d["class_id"] == cls_id:
                    return d["class_name"]
            # Hicbir tespitte bu sinif ID'si yoksa yedek isim dondur
            return f"cls_{cls_id}"

        except Exception as e:
            print(f"[HATA - MultiObjectTracker._find_class_name] {e}")
            traceback.print_exc()
            return f"cls_{cls_id}"
