"""
detector.py
-----------
Teknofest 2026 coklu nesne takip sistemi icin YOLOv8 tespit modulu.

YOLO ile goruntu isleme/plaka-hedef tespiti.

--- YOLO Nedir? ---
YOLO (You Only Look Once), gercek zamanli nesne tespit algoritmasidir.
Goruntunun tamami tek seferde sinir agina verilir ve her hucre icin
sinif olasiliklari + sinir kutulari (bounding box) hesaplanir.
Bu sayede goruntu basina tek bir ileri gecis (forward pass) yeterlidir;
bu da YOLO'yu diger iki asamali yontemlere gore cok hizli yapar.

Bu moduldeki Detector sinifi:
  1. Egitilmis .pt model dosyasini yukler (YOLOv8 formati)
  2. Gelen her video karesini modele vererek tespit yapar
  3. Tespit sonuclarini [bbox, confidence, class_id, class_name]
     formatinda listeleyip dondurur
"""

# --- Standart kutuphane importlari ---
import os                   # Ortam degiskeni ayarlamak icin (YOLO_CONFIG_DIR)
from pathlib import Path    # Dosya yolu islemleri icin platform-bagimsiz arayuz
import traceback            # Hata ayiklama icin detayli stack trace

# --- PyTorch ---
# YOLO modeli PyTorch tabanli calistigi icin torch gereklidir.
# Ayrica GPU (CUDA) / Apple MPS cihaz kontrolu icin kullanilir.
import torch

# --- YOLO yapilandirma dizini ---
# Ultralytics kutuphanesi model cache ve config dosyalarini bu dizine yazar.
# Varsayilan olarak kullanici ev dizinine yazmasin diye proje icinde
# ".ultralytics" klasoru olusturup YOLO_CONFIG_DIR ortam degiskenine atiyoruz.
_YOLO_CONFIG_DIR = Path(".ultralytics").resolve()
_YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)    # Dizin yoksa olustur
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CONFIG_DIR))  # Sadece bos ise ata

# --- Ultralytics YOLO sinifi ---
# YOLO_CONFIG_DIR ayarlandi, artik YOLO import edilebilir.
# Import sirasi onemli: once ortam degiskeni set edilmeli.
from ultralytics import YOLO


class Detector:
    """Egitilmis YOLO modelini yukler ve kameradan gelen karelerde hedef arar."""

    def __init__(
        self,
        weights: str = "best.pt",
        device: str = "auto",
        confidence: float = 0.25,
        iou: float = 0.5,
        image_size: int = 640,
        classes: list = None,
    ):
        """
        Model dosyasini yukler, cihaz ve tespit esiklerini hazirlar.

        Parametreler:
            weights     : Egitilmis YOLO model dosyasinin yolu (.pt formati).
                          Teknofest yarismasi icin ozel egitilmis model buraya verilir.
            device      : Cikarim (inference) yapilacak donanim:
                          - "auto"  -> GPU varsa CUDA, Apple ise MPS, yoksa CPU secilir
                          - "cuda"  -> NVIDIA GPU zorunlu
                          - "mps"   -> Apple Silicon GPU
                          - "cpu"   -> Yalnizca islemci (en yavas ama her yerde calisir)
            confidence  : Minimum guven esigi (0.0 - 1.0). Bu degerin altindaki
                          tespitler dikkate alinmaz. Dusuk deger = daha cok tespit
                          ama daha cok yanlis pozitif. 0.25 makul bir baslangic.
            iou         : IoU (Intersection over Union) esigi (0.0 - 1.0).
                          Non-Maximum Suppression (NMS) icin kullanilir.
                          Birbirine cok yakin kutulardan zayif olani elenirken
                          bu esik degerine bakilir. 0.5 standart degerdir.
            image_size  : Modele verilen goruntunun piksel boyutu (kare olarak).
                          640 YOLOv8 icin standart; 320 hiz icin, 1280 dogruluk icin.
            classes     : Sadece belirli sinif ID'lerini tespit etmek icin filtre.
                          None ise tum siniflar tespit edilir. Ornegin [0, 2] verirsen
                          sadece 0 ve 2 numarali siniflar dondurulur.
        """
        try:
            # --- Tespit parametrelerini kaydet ---
            self.confidence = confidence    # Guven esigi
            self.iou = iou                  # NMS icin IoU esigi
            self.image_size = image_size    # Model giris boyutu (piksel)
            self.classes = classes          # Sinif filtresi (None = hepsi)

            # --- Otomatik cihaz secimi ---
            # "auto" modunda en uygun donanimi tespit eder.
            # Oncelik sirasi: CUDA (NVIDIA GPU) > MPS (Apple GPU) > CPU
            # Bu mantik, kodun hem masaustu PC'de hem laptop'ta hem de
            # Jetson Nano/Xavier gibi gomulu sistemlerde calismasi icindir.
            if device == "auto":
                if torch.cuda.is_available():
                    # NVIDIA GPU mevcut - en hizli cikarim icin CUDA kullan
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    # Apple Silicon (M1/M2/M3) GPU mevcut - MPS kullan
                    self.device = "mps"
                else:
                    # GPU bulunamadi - CPU ile devam et (yavas ama calisir)
                    self.device = "cpu"
            else:
                # Kullanici acikca cihaz belirtmis, onu kullan
                self.device = device

            # --- Model dosyasi kontrolleri ---
            # Model dosyasi yoksa veya bozuksa erken hata vererek kullaniciyi bilgilendir.
            # Boylece belirsiz YOLO hatalari yerine anlasilir mesajlar gosterilir.
            weights_path = Path(weights)

            # Dosya var mi kontrolu
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Model dosyasi bulunamadi: {weights}. "
                    "config.yaml icindeki model.weights yolunu kontrol edin."
                )

            # Dosya boyutu kontrolu - 1KB'den kucuk dosya bozuk/eksik demektir.
            # Gecerli bir YOLOv8 modeli en az birkac MB olmalidir.
            # Bu kontrol, bos dosya veya eksik indirme durumlarini yakalar.
            if weights_path.stat().st_size < 1024:
                raise ValueError(
                    f"Model dosyasi bos veya eksik gorunuyor: {weights}. "
                    "Egitilmis .pt dosyasini bu yola koyun."
                )

            # --- Kullaniciya bilgi mesajlari ---
            print(f"[Detector] Model yukleniyor: '{weights}' cihaz={self.device}")
            if self.classes:
                print(f"[Detector] Sinif filtresi: {self.classes}")

            # --- YOLO modelini yukle ---
            # YOLO() cagrisi model agirliklarini (.pt dosyasini) parse edip
            # sinir agi mimarisini olusturur. Dosya bozuksa veya format
            # uyumsuzsa burada hata olusabilir, try/except ile yakaliyoruz.
            try:
                self.model = YOLO(weights)
            except Exception as e:
                # Model dosyasi var ama icerik gecersiz olabilir:
                # - Farkli bir YOLO versiyonuyla egitilmis olabilir
                # - Dosya yarim indirilmis olabilir
                # - .pt uzantili ama YOLO modeli olmayan bir dosya olabilir
                raise RuntimeError(
                    f"YOLO modeli yuklenemedi: {weights}. "
                    "Dosyanin egitilmis ve gecerli bir .pt modeli oldugunu kontrol edin."
                ) from e

            # Modeli secilen cihaza (GPU/CPU) tasi
            # Bu adim model agirliklarini GPU bellegine kopyalar (CUDA/MPS icin)
            self.model.to(self.device)

            # --- Sinif isimleri sozlugu ---
            # Model icinde {0: "plaka", 1: "arac", ...} gibi bir sinif haritasi vardir.
            # Bu harita tespit sonuclarinda sinif adlarini gostermek icin kullanilir.
            self.class_names: dict[int, str] = self.model.names
            print(f"[Detector] Model hazir - {len(self.class_names)} sinif")

        except Exception as e:
            print(f"[HATA - Detector.__init__] {e}")
            traceback.print_exc()
            raise

    def detect(self, frame):
        """
        Tek bir kamera karesinde plaka/hedef tespiti yapip kutulari dondurur.

        Isleyis:
          1. Goruntu (numpy array) YOLO modeline verilir
          2. Model goruntudeki tum nesneleri tespit eder
          3. Her tespit icin sinir kutusu (bbox), guven skoru ve sinif bilgisi alinir
          4. Sonuclar liste halinde dondurulur

        Args:
            frame: Kameradan alinan goruntu karesi (numpy.ndarray, BGR formati).
                   OpenCV'nin varsayilan renk uzayi BGR'dir.

        Returns:
            list[dict]: Her eleman bir tespit sonucu iceren sozluk:
                - "bbox"       : [x1, y1, x2, y2] sinir kutusu koordinatlari (piksel)
                - "confidence" : 0.0 - 1.0 arasi guven skoru
                - "class_id"   : Sinif numarasi (int)
                - "class_name" : Sinif adi (str), ornegin "plaka"
        """
        try:
            # --- YOLO cikarim (inference) ---
            # model.predict() goruntunun tamami uzerinde tek gecis yaparak
            # tum nesneleri tespit eder. Donus degeri Results nesnesi listesidir.
            # Parametreler:
            #   source   : Giris goruntusu (numpy array veya dosya yolu)
            #   conf     : Minimum guven esigi - bunun altindaki tespitler filtrelenir
            #   iou      : NMS IoU esigi - cakisan kutulari elemek icin
            #   imgsz    : Goruntu boyutu - model bu boyuta resize eder
            #   device   : Hesaplama cihazi (cuda/mps/cpu)
            #   classes  : Sinif filtresi - None ise tum siniflar
            #   verbose  : False = konsola ekstra log basmaz (performans icin)
            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.image_size,
                device=self.device,
                classes=self.classes,
                verbose=False,
            )

            # --- Sonuc listesi ---
            # Her tespit icin bir sozluk olusturulup bu listeye eklenir
            detections = []

            # --- Sonuclari isle ---
            # results listesi genelde tek eleman icerir (tek goruntu verdik).
            # results[0].boxes, tespit edilen tum kutulari icerir.
            # Eger hicbir nesne tespit edilmediyse boxes None olabilir.
            if results and results[0].boxes is not None:
                boxes = results[0].boxes  # Boxes nesnesi - tum tespitleri icerir

                # Her bir tespit kutusunu isle
                for box in boxes:
                    # box.xyxy[0] : [x1, y1, x2, y2] formati - sol ust ve sag alt kose
                    # .tolist() ile PyTorch tensorunden Python listesine cevir
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # box.conf[0] : Bu tespitin guven skoru (0.0 - 1.0)
                    # Yuksek deger = model daha emin
                    conf = float(box.conf[0])

                    # box.cls[0] : Tespit edilen sinifin ID numarasi
                    cls_id = int(box.cls[0])

                    # Sinif ID'sinden okunabilir sinif adina donusum
                    # Eger ID bilinmiyorsa "cls_X" formatinda yedek isim kullan
                    cls_name = self.class_names.get(cls_id, f"cls_{cls_id}")

                    # Tespit sonucunu sozluk olarak listeye ekle
                    # bbox koordinatlari int'e yuvarlanir (piksel degerleri)
                    detections.append(
                        {
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "confidence": conf,
                            "class_id": cls_id,
                            "class_name": cls_name,
                        }
                    )

            # Tespit listesini dondur (bos olabilir - hicbir nesne bulunamadiysa)
            return detections

        except Exception as e:
            print(f"[HATA - Detector.detect] {e}")
            traceback.print_exc()
            return []
