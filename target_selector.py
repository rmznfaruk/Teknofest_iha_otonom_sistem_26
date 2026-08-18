"""
target_selector.py
------------------
Teknofest 2026 - Gelismis Hedef Secici 

Hangi hedefin secilecegini ve merkeze gore hatayi hesaplar.

ID switching sorununu cozmek icin:
  - Sadece track_id'ye degil spatial proximity'e de bakiyor
  - Kilitli hedef kaybolunca yeni ID'leri pozisyon + IoU bazli eslestiriyor
  - Son bilinen pozisyon + hiz tahmini ile kayip frame'lerde konum tahmin ediyor
  - EMA hiz filtresi ile ani hareket spike'larini yumusutuyor

v4 degisiklikleri:
  - TargetLossState enum ile kademeli hedef kaybi yonetimi eklendi
  - TRACKING -> COAST -> SEARCH -> RETURN -> LOST gecisleri tanimlandi
  - Tahmin clamp'lemesi: tahminler frame sinirlarinin disina cikamaz
  - Kopru modu: kopru gecislerinde uzatilmis coast suresi
  - Arama deseni onerisi: son hiz vektorune gore arama yonu
"""

import math
import traceback
from enum import Enum, auto
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Hedef kaybi durum makinesi (state machine) icin enum tanimlamasi.
# Bu enum, hedefin kaybolma surecindeki asamalari temsil eder.
# Her asama farkli bir strateji gerektirir (tahmin, arama, geri donus vb.)
# ---------------------------------------------------------------------------
class TargetLossState(Enum):
    """
    Hedef kaybi durum makinesi icin olasi durumlari tanimlar.

    TRACKING : Hedef aktif olarak gorulmekte, normal takip devam ediyor.
    COAST    : Hedef yeni kayboldu, tahmin ile devam ediliyor (azaltilmis hiz).
    SEARCH   : Coast suresi doldu, genis arama moduna gecildi, esik dusuruldu.
    RETURN   : Arama basarisiz, son bilinen konuma geri donus sinyali veriliyor.
    LOST     : Tum sureler doldu, hedef tamamen kaybedildi, kilit serbest.
    """

    TRACKING = auto()   # Normal takip durumu - hedef gorunuyor
    COAST = auto()      # Kisa sureli kayip - tahminle devam et
    SEARCH = auto()     # Orta sureli kayip - genis arama yap
    RETURN = auto()     # Uzun sureli kayip - son konuma geri don
    LOST = auto()       # Tamamen kayip - kilidi birak


class TargetSelector:
    """
    Takip edilen hedefi secer, kayipta kademeli strateji uygular,
    tahmin eder ve ID kopmasini azaltir.

    Kademeli kayip yonetimi:
      1) TRACKING : Hedef frame'de gorunuyor, normal islem
      2) COAST    : 0 ~ coast_frames arasi, yavaslatilmis tahminle devam
      3) SEARCH   : coast_frames ~ search_timeout arasi, genis arama
      4) RETURN   : search_timeout ~ return_timeout arasi, geri donus sinyali
      5) LOST     : return_timeout asildi, kilit tamamen sifirlandi

    Kopru modu aktifken coast suresi bridge_coast_frames'e uzatilir.
    Bu, kopru altindan gecen hedeflerin kaybolmamasini saglar.
    """

    def __init__(
        self,
        frame_w: int = 1280,
        frame_h: int = 720,
        lost_timeout_frames: int = 120,
        coast_frames: int = 12,
        reacquire_dist_thresh: float = 0.45,
        reacquire_iou_thresh: float = 0.05,
        center_weight: float = 0.4,
        area_weight: float = 0.3,
        conf_weight: float = 0.2,
        proximity_weight: float = 0.1,
        bbox_smoothing: float = 0.35,
        search_timeout_frames: int = 300,
        return_timeout_frames: int = 450,
        bridge_coast_frames: int = 60,
    ):
        """
        Hedef kilidi, geri yakalama, tahmin ve kademeli kayip ayarlarini hazirlar.

        Parametreler:
            frame_w               : Goruntu genisligi (piksel). Varsayilan 1280.
            frame_h               : Goruntu yuksekligi (piksel). Varsayilan 720.
            lost_timeout_frames   : Hedefin tamamen kayip sayildigi frame esigi.
                                    Bu deger artik return_timeout_frames ile birlikte
                                    kullanilir; geriye uyumluluk icin korunmustur.
            coast_frames          : Tahminle devam edilecek frame sayisi (COAST suresi).
                                    Bu sure icerisinde hedef gorulmese bile tahmin
                                    pozisyon ile devam edilir, hiz azaltilir.
            reacquire_dist_thresh : Geri yakalama icin max normalize uzaklik esigi.
                                    0.0 = ayni nokta, 1.0 = kosegenin tamami.
            reacquire_iou_thresh  : Geri yakalama icin min IoU esigi.
                                    Tahmin edilen kutu ile adayin ortusme orani.
            center_weight         : Ilk kilitlenmede merkeze yakinlik agirligi.
            area_weight           : Ilk kilitlenmede alan buyuklugu agirligi.
            conf_weight           : Ilk kilitlenmede guven skoru agirligi.
            proximity_weight      : Ilk kilitlenmede son konuma yakinlik agirligi.
            bbox_smoothing        : Kutu yumusatma katsayisi (0=eski, 1=yeni).
                                    Dusuk deger daha yavas ama stabil takip saglar.
            search_timeout_frames : SEARCH modundan RETURN moduna gecis esigi.
                                    Bu kadar frame boyunca arama yapilir, bulunamazsa
                                    geri donus sinyali verilir.
            return_timeout_frames : RETURN modundan LOST moduna gecis esigi.
                                    Bu deger asildiginda hedef tamamen kaybedilmis
                                    kabul edilir ve kilit sifirlenir.
            bridge_coast_frames   : Kopru modu aktifken coast suresi bu degere uzar.
                                    Kopru altindan gecen hedefin gecici kaybini tolere
                                    etmek icin normal coast_frames'den daha buyuk olmali.
        """
        try:
            # --- Cerceve boyut bilgileri ---
            # Goruntu cercevesinin genislik ve yuksekligi; tahmin sinirlamasi ve
            # normalize uzaklik hesaplamalari icin kullanilir
            self.frame_w = frame_w
            self.frame_h = frame_h

            # --- Temel kayip zaman asimi ---
            # Eski uyumluluk parametresi; artik kademeli sistem bunu da kontrol eder
            self.lost_timeout_frames = lost_timeout_frames

            # --- Coast (tahminle suruklenme) frame sayisi ---
            # Hedef kaybolunca bu kadar frame boyunca tahmin pozisyonu kullanilir
            self.coast_frames = coast_frames

            # --- Geri yakalama esikleri ---
            # ID degistiginde eski hedefe benzer yeni takibi bulmak icin kullanilir
            self.reacquire_dist_thresh = reacquire_dist_thresh
            self.reacquire_iou_thresh = reacquire_iou_thresh

            # --- Ilk kilitlenme skor agirliklari ---
            # Birden fazla hedef varken hangisine kilitlenilecegiini belirler
            self.center_weight = center_weight
            self.area_weight = area_weight
            self.conf_weight = conf_weight
            self.proximity_weight = proximity_weight

            # --- Kutu yumusatma katsayisi ---
            # EMA filtresi; ani kutu ziplamalarini engeller
            self.bbox_smoothing = bbox_smoothing

            # --- Kademeli kayip yonetimi parametreleri ---
            # SEARCH modundan RETURN moduna gecis icin frame esigi
            self.search_timeout_frames = search_timeout_frames
            # RETURN modundan LOST moduna gecis icin frame esigi
            self.return_timeout_frames = return_timeout_frames
            # Kopru gecisi sirasinda kullanilacak uzatilmis coast suresi
            self.bridge_coast_frames = bridge_coast_frames

            # --- Dahili durum degiskenleri ---
            # Kilitli hedefin track_id degeri; None ise kilitlenme yok
            self._locked_id: Optional[int] = None
            # Kilitli hedefin kac frame'dir gorunmedigini sayar
            self._frames_lost: int = 0
            # Son gorulen cerceveleme kutusu [x1, y1, x2, y2]
            self._last_bbox: Optional[list] = None
            # Son hesaplanan hedef merkezi (cx, cy)
            self._last_center: Optional[tuple] = None
            # EMA ile yumusatilmis hiz vektoru [vx, vy] (piksel/frame)
            self._last_velocity: list = [0.0, 0.0]
            # Son gorulen hedefin kutu alani (piksel^2)
            self._last_area: float = 0.0

            # --- Kademeli kayip durum makinesi ---
            # Baslangic durumu TRACKING (henuz hedef secilmedi ama kayip da degil)
            self._loss_state: TargetLossState = TargetLossState.TRACKING

            # --- Kopru modu ---
            # Kopru modu aktif oldugunda coast suresi uzatilir
            self._bridge_mode: bool = False
        except Exception as e:
            print(f'[HATA - TargetSelector.__init__] {e}')
            traceback.print_exc()
            raise

    # =======================================================================
    # Genel erisim ozellikleri (properties)
    # =======================================================================

    @property
    def locked_id(self) -> Optional[int]:
        """Su an kilitli hedefin takip ID'sini verir. Kilit yoksa None doner."""
        try:
            return self._locked_id
        except Exception as e:
            print(f'[HATA - TargetSelector.locked_id] {e}')
            traceback.print_exc()
            return None

    @property
    def is_locked(self) -> bool:
        """
        Bir hedefe kilitlenilip kilitlenilmedigini soyler.
        True ise su anda aktif bir hedef kilidi mevcut.
        """
        try:
            return self._locked_id is not None
        except Exception as e:
            print(f'[HATA - TargetSelector.is_locked] {e}')
            traceback.print_exc()
            return False

    @property
    def frames_lost(self) -> int:
        """
        Kilitli hedefin kac frame'dir gorulmedigini verir.
        0 ise hedef en son frame'de gorundu.
        """
        try:
            return self._frames_lost
        except Exception as e:
            print(f'[HATA - TargetSelector.frames_lost] {e}')
            traceback.print_exc()
            return 0

    @property
    def has_recent_target(self) -> bool:
        """
        Kisa hedef kaybinda tahminle devam edilebilir mi kontrol eder.
        Aktif coast frame limiti icerisindeyse True doner.
        Kopru modunda aktif coast frame limiti daha yuksektir.
        """
        try:
            # Kopru modunda coast suresi uzatilmis degeri kullan
            active_coast = self._get_active_coast_frames()
            return self._locked_id is not None and self._frames_lost <= active_coast
        except Exception as e:
            print(f'[HATA - TargetSelector.has_recent_target] {e}')
            traceback.print_exc()
            return False

    @property
    def loss_state(self) -> TargetLossState:
        """
        Su anki hedef kaybi durumunu (TargetLossState) disariya acar.
        Ust katmanlar bu degere bakarak strateji belirleyebilir:
          - TRACKING : Normal PID kontrolu
          - COAST    : Azaltilmis hizla tahmine dayali kontrol
          - SEARCH   : Genis arama deseni uygula
          - RETURN   : Son bilinen konuma geri don
          - LOST     : Yeni hedef ara veya gorevi durdur
        """
        try:
            return self._loss_state
        except Exception as e:
            print(f'[HATA - TargetSelector.loss_state] {e}')
            traceback.print_exc()
            return TargetLossState.LOST

    @property
    def bridge_mode(self) -> bool:
        """
        Kopru modunun aktif olup olmadigini sorgular.
        True ise coast suresi bridge_coast_frames degerine uzatilmistir.
        Bu mod, hedefin kopru altindan gecerken gecici olarak kaybolmasini
        tolere etmek icin kullanilir.
        """
        try:
            return self._bridge_mode
        except Exception as e:
            print(f'[HATA - TargetSelector.bridge_mode] {e}')
            traceback.print_exc()
            return False

    # =======================================================================
    # Kopru modu yonetimi
    # =======================================================================

    def enter_bridge_mode(self) -> None:
        """
        Kopru modunu aktif eder.

        Kopru modu aktifken, coast suresi normal coast_frames yerine
        bridge_coast_frames degerine uzatilir. Bu sayede hedef kopru
        altindan gecerken uzun sureli kayba ragmen tahminle devam edilir.

        Tipik kullanim: Goruntu isleme veya harita verisi kopru algilayinca
        bu metod cagirilir.
        """
        try:
            self._bridge_mode = True
        except Exception as e:
            print(f'[HATA - TargetSelector.enter_bridge_mode] {e}')
            traceback.print_exc()

    def exit_bridge_mode(self) -> None:
        """
        Kopru modunu deaktif eder.

        Coast suresi tekrar normal coast_frames degerine doner.
        Kopru bolgesi terk edildiginde veya hedef tekrar goruldugunde
        bu metod cagirilir.
        """
        try:
            self._bridge_mode = False
        except Exception as e:
            print(f'[HATA - TargetSelector.exit_bridge_mode] {e}')
            traceback.print_exc()

    # =======================================================================
    # Ana hedef secme metodu
    # =======================================================================

    def select(self, tracks: list, frame_shape: tuple) -> Optional[object]:
        """
        Aktif takipler icinden gorev hedefini secer veya eski hedefi geri yakalar.
        Ayrica kademeli kayip durumunu (_loss_state) gunceller.

        Islem sirasi:
          1) Takip listesi bos ise: kayip frame sayacini artir, durum gecislerini
             kontrol et (COAST->SEARCH->RETURN->LOST), None dondur.
          2) Kilitli ID hala listede mi kontrol et; varsa guncelle, TRACKING yap.
          3) Kilitli ID yoksa: spatial recovery dene (ID switch olmus olabilir).
          4) Recovery basarisizsa: kayip sayacini artir, durum gecislerini kontrol et.
          5) Hic kilit yoksa: skor bazli ilk kilitlenmeyi yap.

        Parametreler:
            tracks      : Aktif takip nesnelerinin listesi. Her birinde
                          .track_id, .center, .bbox, .confidence alanlari olmali.
            frame_shape : Goruntu boyutu tuple (yukseklik, genislik, ...).

        Dondurur:
            Secilen takip nesnesini veya None (hedef bulunamadiginda).
        """
        try:
            # --- Takip listesi bos: hic hedef gorunmuyor ---
            if not tracks:
                # Kayip frame sayacini bir artir
                self._frames_lost += 1

                # Kademeli kayip durumunu guncelle
                self._update_loss_state()

                # Eger tamamen kayip durumuna gelinmisse kilidi sifirla
                if self._loss_state == TargetLossState.LOST:
                    self._reset_lock()

                return None

            # Goruntu boyutlarini al (yukseklik, genislik)
            h, w = frame_shape[:2]

            # --- 1. Kilitli ID hala aktif mi kontrol et ---
            if self._locked_id is not None:
                # Tum takipleri gez, kilitli ID'yi ara
                for tr in tracks:
                    if tr.track_id == self._locked_id:
                        # Hedef bulundu! Son konum bilgilerini guncelle
                        self._update_last_known(tr)
                        # Kayip sayacini sifirla
                        self._frames_lost = 0
                        # Durumu TRACKING'e cek (normal takip)
                        self._loss_state = TargetLossState.TRACKING
                        return tr

                # --- Kilitli ID listede yok - muhtemelen ID switching oldu ---
                # Kayip sayacini artir
                self._frames_lost += 1

                # --- 2. Spatial recovery: pozisyon + IoU bazli eslestirme dene ---
                recovered = self._try_recover(tracks)
                if recovered is not None:
                    # Basarili recovery! Eski ID'yi logla, yeni ID'ye gec
                    old_id = self._locked_id
                    self._locked_id = recovered.track_id
                    self._frames_lost = 0
                    self._update_last_known(recovered)
                    # Durumu TRACKING'e geri al cunku hedef tekrar yakalandi
                    self._loss_state = TargetLossState.TRACKING
                    print(f"[Selector] ID recovery: {old_id} -> {recovered.track_id}")
                    return recovered

                # Recovery basarisiz - kademeli kayip durumunu guncelle
                self._update_loss_state()

                # Eger tamamen kayip durumuna gelinmisse kilidi sifirla
                if self._loss_state == TargetLossState.LOST:
                    self._reset_lock()

                return None

            # --- 3. Ilk kilitlenme: henuz hicbir hedefe kilitlenilmemis ---
            # Tum adaylari skorla ve en uygununu sec
            best = self._score_and_select(tracks, w, h)
            if best is not None:
                # Yeni hedefe kilitlen
                self._locked_id = best.track_id
                self._frames_lost = 0
                self._update_last_known(best)
                # Durum: normal takip basliyor
                self._loss_state = TargetLossState.TRACKING
                print(f"[Selector] Kilitlendi: ID={best.track_id}")
            return best
        except Exception as e:
            print(f'[HATA - TargetSelector.select] {e}')
            traceback.print_exc()
            return None

    # =======================================================================
    # Hata hesaplama
    # =======================================================================

    def get_error(self, target, frame_shape: tuple):
        """
        Hedefin kamera merkezine gore x/y hatasini normalize eder.

        Eger hedef None ise (kayip durumda) ve yakinda bir tahmin varsa,
        tahmini merkezi kullanarak hata hesaplar. Bu sayede PID kontrolcusu
        coast sirasinda bile calismaya devam eder.

        Parametreler:
            target      : Secilmis hedef nesnesi veya None.
            frame_shape : Goruntu boyutu (yukseklik, genislik, ...).

        Dondurur:
            (error_x, error_y) : -1.0 ile +1.0 arasi normalize hatalar.
            error_x > 0 : hedef sagda, error_x < 0 : hedef solda
            error_y > 0 : hedef asagida, error_y < 0 : hedef yukarda
        """
        try:
            if target is None:
                # Hedef yok - yakin zamanda tahmin mumkun mu kontrol et
                if not self.has_recent_target:
                    # Tahmin de mumkun degil, sifir hata dondur (hover/dur)
                    return 0.0, 0.0
                # Tahmin edilen merkezi al
                pred = self._predicted_center()
                if pred is None:
                    # Tahmin hesaplanamadi (veri eksik), sifir hata dondur
                    return 0.0, 0.0
                tcx, tcy = pred
            else:
                # Hedef gorunuyor, gercek merkezi kullan
                tcx, tcy = target.center

            # Goruntu boyutlarini al
            h, w = frame_shape[:2]

            # Normalize hata: merkez ile hedef arasi fark / yarim cerceve
            # Sonuc -1.0 ile +1.0 arasinda olur
            error_x = (tcx - w / 2.0) / (w / 2.0)
            error_y = (tcy - h / 2.0) / (h / 2.0)
            return error_x, error_y
        except Exception as e:
            print(f'[HATA - TargetSelector.get_error] {e}')
            traceback.print_exc()
            return 0.0, 0.0

    # =======================================================================
    # Tahmin edilen kutu erisimi
    # =======================================================================

    def predicted_bbox(self) -> Optional[list]:
        """
        Hedef kayboldugunda son hizdan tahmini cerceveleme kutusunu dondurur.
        Kutu degerleri frame sinirlarinin disina cikamaz (clamped).

        Dondurur:
            [x1, y1, x2, y2] listesi veya None (tahmin mumkun degilse).
        """
        try:
            return self._predicted_bbox()
        except Exception as e:
            print(f'[HATA - TargetSelector.predicted_bbox] {e}')
            traceback.print_exc()
            return None

    # =======================================================================
    # Sifirlama
    # =======================================================================

    def reset(self) -> None:
        """
        Hedef kilidini, tahmin hafizasini ve kayip durumunu tamamen sifirlar.
        Yeni bir gorev baslatirken veya manuel sifirlama gerektiginde cagirilir.
        """
        try:
            self._reset_lock()
        except Exception as e:
            print(f'[HATA - TargetSelector.reset] {e}')
            traceback.print_exc()

    # =======================================================================
    # Arama deseni onerisi
    # =======================================================================

    def get_search_pattern(self) -> dict:
        """
        Son bilinen hiz vektorune dayanarak bir arama yonu ve mesafe onerisi dondurur.

        Bu metod ozellikle SEARCH durumunda faydalidir. Drone'un hangi yone
        dogru arama yapmasi gerektigini belirlemek icin son hiz vektorunun
        yonu ve buyuklugu kullanilir.

        Donen sozluk alanlari:
            direction_deg : Arama yonu (derece, 0=sag, 90=asagi, saat yonunde).
                            Eger hiz sifira yakinsa -1.0 doner (yon belirsiz).
            speed_estimate: Son bilinen hiz buyuklugu (piksel/frame).
                            Arama yaricapini belirlemek icin kullanilabilir.
            suggested_dx  : Onerilen x yone gitme miktari (normalize, -1..+1).
            suggested_dy  : Onerilen y yone gitme miktari (normalize, -1..+1).
            confidence    : Onerinin guvenilirligi (0.0 - 1.0). Hiz buyudukce
                            yon tahminine guven artar. Cok dusuk hizlarda
                            arama yonu guvenilir degildir.

        Dondurur:
            dict : Yukaridaki alanlari iceren sozluk.
        """
        try:
            vx, vy = self._last_velocity

            # Hiz buyuklugunu (magnitude) hesapla
            speed = math.hypot(vx, vy)

            # Minimum hiz esigi - bunun altinda yon bilgisi guvenilir degil
            min_speed_threshold = 0.5  # piksel/frame

            if speed < min_speed_threshold:
                # Hiz cok dusuk, yon tahmini yapilamaz
                return {
                    "direction_deg": -1.0,
                    "speed_estimate": speed,
                    "suggested_dx": 0.0,
                    "suggested_dy": 0.0,
                    "confidence": 0.0,
                }

            # Hiz vektorunun acisini hesapla (derece cinsinden)
            # atan2(vy, vx) radyan verir; saat yonunde, 0=sag
            direction_rad = math.atan2(vy, vx)
            direction_deg = math.degrees(direction_rad)

            # Aciyi 0-360 araligina normalize et
            if direction_deg < 0:
                direction_deg += 360.0

            # Normalize onerilen hareket yonu (-1..+1 arasi)
            # Hiz vektorunun birim vektoru
            suggested_dx = vx / speed
            suggested_dy = vy / speed

            # Guven hesapla: hiz arttikca guven de artar (maks 1.0)
            # 10 piksel/frame hizda tam guven varsayiyoruz
            max_confidence_speed = 10.0
            confidence = min(speed / max_confidence_speed, 1.0)

            return {
                "direction_deg": direction_deg,
                "speed_estimate": speed,
                "suggested_dx": suggested_dx,
                "suggested_dy": suggested_dy,
                "confidence": confidence,
            }
        except Exception as e:
            print(f'[HATA - TargetSelector.get_search_pattern] {e}')
            traceback.print_exc()
            return {
                "direction_deg": -1.0,
                "speed_estimate": 0.0,
                "suggested_dx": 0.0,
                "suggested_dy": 0.0,
                "confidence": 0.0,
            }

    # =======================================================================
    # Dahili yardimci metodlar
    # =======================================================================

    def _get_active_coast_frames(self) -> int:
        """
        Su anki mod icin gecerli coast frame limitini dondurur.

        Kopru modu aktifse bridge_coast_frames, degilse normal coast_frames
        degerini dondurur. Bu, kopru altindan gecen hedefin daha uzun
        sure tahminle takip edilmesini saglar.

        Dondurur:
            int : Aktif coast frame limiti.
        """
        try:
            if self._bridge_mode:
                # Kopru modu aktif: uzatilmis coast suresi kullan
                return self.bridge_coast_frames
            # Normal mod: standart coast suresi kullan
            return self.coast_frames
        except Exception as e:
            print(f'[HATA - TargetSelector._get_active_coast_frames] {e}')
            traceback.print_exc()
            return self.coast_frames

    def _update_loss_state(self) -> None:
        """
        Kayip frame sayisina (_frames_lost) gore kademeli kayip durumunu gunceller.

        Gecis siralamasi:
            frames_lost == 0                                  -> TRACKING
            0 < frames_lost <= active_coast_frames            -> COAST
            active_coast_frames < frames_lost <= search_timeout -> SEARCH
            search_timeout < frames_lost <= return_timeout    -> RETURN
            frames_lost > return_timeout                      -> LOST

        Bu metod her kayip frame'de cagirilir ve _loss_state degerini
        uygun duruma gecirir. Ust katman bu duruma bakarak strateji
        belirleyebilir (ornegin PID kazancini dusurme, arama deseni vb.)
        """
        try:
            # Aktif coast limitini al (kopru moduna bagli)
            active_coast = self._get_active_coast_frames()

            if self._frames_lost <= 0:
                # Hedef gorunuyor, normal takip
                self._loss_state = TargetLossState.TRACKING

            elif self._frames_lost <= active_coast:
                # Coast asamasi: tahminle devam et, hizi azalt
                self._loss_state = TargetLossState.COAST

            elif self._frames_lost <= self.search_timeout_frames:
                # Arama asamasi: genis bolgede hedefi ara
                self._loss_state = TargetLossState.SEARCH

            elif self._frames_lost <= self.return_timeout_frames:
                # Geri donus asamasi: son bilinen konuma don
                self._loss_state = TargetLossState.RETURN

            else:
                # Tum sureler doldu: hedef tamamen kayip
                self._loss_state = TargetLossState.LOST
        except Exception as e:
            print(f'[HATA - TargetSelector._update_loss_state] {e}')
            traceback.print_exc()

    def _reset_lock(self) -> None:
        """
        Ic hedef hafizasini ve kayip durumunu tamamen temizler.
        Yeni bir hedef aranabilmesi icin tum degiskenleri sifirlar.

        Sifirlanan degerler:
          - _locked_id    : None (kilit yok)
          - _frames_lost  : 0
          - _last_bbox    : None
          - _last_center  : None
          - _last_velocity: [0, 0]
          - _last_area    : 0
          - _loss_state   : TRACKING (baslangic durumu)
          - _bridge_mode  : False (kopru modu kapali)
        """
        try:
            self._locked_id = None
            self._frames_lost = 0
            self._last_bbox = None
            self._last_center = None
            self._last_velocity = [0.0, 0.0]
            self._last_area = 0.0
            # Kayip durumunu baslangica cek
            self._loss_state = TargetLossState.TRACKING
            # Kopru modunu kapat (yeni hedef icin temiz baslangic)
            self._bridge_mode = False
        except Exception as e:
            print(f'[HATA - TargetSelector._reset_lock] {e}')
            traceback.print_exc()

    def _update_last_known(self, tr) -> None:
        """
        Son hedef konumunu yumusatarak hafizaya alir ve hiz vektorunu gunceller.

        EMA (Exponential Moving Average) filtresi kullanarak:
          1) Kutu koordinatlarini yumusat (ani ziplamalari engelle)
          2) Yeni merkezi hesapla
          3) Hiz vektorunu EMA ile guncelle (spike'lari yumusut)
          4) Kutu alanini kaydet (geri yakalama icin)

        Parametreler:
            tr : Takip nesnesi (.bbox alani olmali, [x1, y1, x2, y2]).
        """
        try:
            # Ham kutu koordinatlarini al
            raw_bbox = list(tr.bbox)

            if self._last_bbox is not None:
                # Onceki kutu mevcut: EMA yumusatma uygula
                # a = bbox_smoothing: 1'e yakin -> yeni veriye daha yakin
                # a = 0'a yakin -> eski veriye daha yakin (daha stabil)
                a = self.bbox_smoothing
                smooth_bbox = [
                    a * raw_bbox[i] + (1.0 - a) * self._last_bbox[i]
                    for i in range(4)
                ]
            else:
                # Ilk olcum: yumusatma yok, ham degeri direkt kullan
                smooth_bbox = raw_bbox

            # Yumusatilmis kutudan merkez noktasini hesapla
            new_center = (
                (smooth_bbox[0] + smooth_bbox[2]) / 2.0,
                (smooth_bbox[1] + smooth_bbox[3]) / 2.0,
            )

            if self._last_center is not None:
                # Hiz vektoru guncelleme: EMA ile yumusat
                # alpha = 0.6: yeni hiza %60, eski hiza %40 agirlik
                alpha = 0.6
                self._last_velocity[0] = (alpha * (new_center[0] - self._last_center[0])
                                          + (1 - alpha) * self._last_velocity[0])
                self._last_velocity[1] = (alpha * (new_center[1] - self._last_center[1])
                                          + (1 - alpha) * self._last_velocity[1])

            # Son merkezi ve kutuyu hafizaya al
            self._last_center = new_center
            self._last_bbox = smooth_bbox

            # Kutu alanini hesapla ve kaydet (geri yakalama icin kullanilir)
            x1, y1, x2, y2 = smooth_bbox
            self._last_area = float((x2 - x1) * (y2 - y1))
        except Exception as e:
            print(f'[HATA - TargetSelector._update_last_known] {e}')
            traceback.print_exc()

    def _predicted_center(self) -> Optional[Tuple[float, float]]:
        """
        Son konum ve hizdan hedef merkezini tahmin eder.
        Tahmin edilen merkez frame sinirlarinin disina cikamaz (clamped).

        Hesaplama:
            px = son_merkez_x + hiz_x * kayip_frame_sayisi
            py = son_merkez_y + hiz_y * kayip_frame_sayisi

        COAST durumunda hiz azaltma uygulanabilir (gelecekte).
        Su anda lineer tahmin yapilir, clamp ile sinirlanir.

        Dondurur:
            (px, py) : Tahmin edilen merkez koordinatlari veya None.
        """
        try:
            if self._last_center is None:
                # Son konum bilgisi yok, tahmin yapilamaz
                return None

            # Kayip frame sayisi (en az 1, bolme hatasini onle)
            frames = max(1, self._frames_lost)

            # Lineer tahmin: konum + hiz * zaman
            px = self._last_center[0] + self._last_velocity[0] * frames
            py = self._last_center[1] + self._last_velocity[1] * frames

            # --- Tahmin sinirlamasi (clamping) ---
            # Tahmin edilen merkez frame disina cikamaz
            # x ekseni: 0 ile frame_w arasi
            px = max(0.0, min(float(self.frame_w), px))
            # y ekseni: 0 ile frame_h arasi
            py = max(0.0, min(float(self.frame_h), py))

            return (px, py)
        except Exception as e:
            print(f'[HATA - TargetSelector._predicted_center] {e}')
            traceback.print_exc()
            return None

    def _predicted_bbox(self) -> Optional[list]:
        """
        Son kutu ve hizdan hedef cerceveleme kutusunu tahmin eder.
        Tahmin edilen kutu frame sinirlarinin disina cikamaz (clamped).

        Hesaplama:
            dx = hiz_x * kayip_frame_sayisi
            dy = hiz_y * kayip_frame_sayisi
            tahmin_kutu = [x1+dx, y1+dy, x2+dx, y2+dy]

        Clamp islemi sonrasi kutu tamamen frame icinde kalir.
        Kutu boyutu korunur, sadece pozisyon sinirlanir.

        Dondurur:
            [x1, y1, x2, y2] : Tahmin edilen kutu veya None.
        """
        try:
            if self._last_bbox is None:
                # Son kutu bilgisi yok, tahmin yapilamaz
                return None

            # Kayip frame sayisi
            frames = max(1, self._frames_lost)

            # Lineer konum kaymasi
            dx = self._last_velocity[0] * frames
            dy = self._last_velocity[1] * frames

            # Tahmini kutuyu hesapla
            x1, y1, x2, y2 = self._last_bbox
            pred_x1 = x1 + dx
            pred_y1 = y1 + dy
            pred_x2 = x2 + dx
            pred_y2 = y2 + dy

            # --- Tahmin sinirlamasi (clamping) ---
            # Kutunun genislik ve yuksekligini koru
            box_w = pred_x2 - pred_x1
            box_h = pred_y2 - pred_y1

            # x ekseninde sinirla: kutu frame disina cikmasin
            if pred_x1 < 0.0:
                # Sol taraftan tasiyor, kutunun tamamini saga kaydir
                pred_x1 = 0.0
                pred_x2 = box_w
            if pred_x2 > float(self.frame_w):
                # Sag taraftan tasiyor, kutunun tamamini sola kaydir
                pred_x2 = float(self.frame_w)
                pred_x1 = pred_x2 - box_w

            # y ekseninde sinirla: kutu frame disina cikmasin
            if pred_y1 < 0.0:
                # Ust taraftan tasiyor, kutunun tamamini asagi kaydir
                pred_y1 = 0.0
                pred_y2 = box_h
            if pred_y2 > float(self.frame_h):
                # Alt taraftan tasiyor, kutunun tamamini yukari kaydir
                pred_y2 = float(self.frame_h)
                pred_y1 = pred_y2 - box_h

            # Son guvenlik: negatif koordinatlari sifira clamp'le
            pred_x1 = max(0.0, pred_x1)
            pred_y1 = max(0.0, pred_y1)

            return [pred_x1, pred_y1, pred_x2, pred_y2]
        except Exception as e:
            print(f'[HATA - TargetSelector._predicted_bbox] {e}')
            traceback.print_exc()
            return None

    def _iou(self, a: list, b: list) -> float:
        """
        Iki cerceveleme kutusunun ne kadar ortustugunu (Intersection over Union) hesaplar.

        IoU = Kesisim Alani / Birlesim Alani
        Deger 0.0 (hic ortusme yok) ile 1.0 (tamamen ayni kutu) arasi olur.

        Bu metrik, geri yakalama sirasinda adayin tahmin edilen kutuyla
        ne kadar uyumlu oldugunu olcmek icin kullanilir.

        Parametreler:
            a : Birinci kutu [x1, y1, x2, y2]
            b : Ikinci kutu [x1, y1, x2, y2]

        Dondurur:
            float : IoU degeri (0.0 - 1.0).
        """
        try:
            # Kesisim bolgesinin koordinatlarini hesapla
            ix1 = max(a[0], b[0])  # Kesisim sol kenari
            iy1 = max(a[1], b[1])  # Kesisim ust kenari
            ix2 = min(a[2], b[2])  # Kesisim sag kenari
            iy2 = min(a[3], b[3])  # Kesisim alt kenari

            # Kesisim var mi kontrol et
            if ix2 <= ix1 or iy2 <= iy1:
                # Kesisim yok, kutular birbirinden ayri
                return 0.0

            # Kesisim alanini hesapla
            inter = (ix2 - ix1) * (iy2 - iy1)

            # Her iki kutunun alanini hesapla
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])

            # Birlesim alani = toplam alan - kesisim (cift sayimi onle)
            union = area_a + area_b - inter

            # IoU oranini dondur (bolme hatasi kontrolu ile)
            return inter / union if union > 0 else 0.0
        except Exception as e:
            print(f'[HATA - TargetSelector._iou] {e}')
            traceback.print_exc()
            return 0.0

    def _norm_dist(self, tr) -> float:
        """
        Takip nesnesinin tahmini hedef konumuna olan normalize uzakligini hesaplar.

        Normalizasyon: uzaklik / cerceve kosegeni
        Bu sayede sonuc 0.0 (ayni nokta) ile ~1.0 (en uzak kose) arasi olur.
        Cozunurlukten bagimsiz karsilastirma yapilabilir.

        Parametreler:
            tr : Takip nesnesi (.center alani olmali).

        Dondurur:
            float : Normalize uzaklik (0.0 - 1.0+).
        """
        try:
            # Tahmini hedef merkezini al
            pred = self._predicted_center()
            if pred is None:
                # Tahmin yok, max uzaklik dondur (aday elenmez ama skor dusuk olur)
                return 1.0

            # Cerceve kosegenini hesapla (normalizasyon bagi)
            diag = math.hypot(self.frame_w, self.frame_h)

            # Oklidyen uzaklik / kosegen = normalize uzaklik
            return math.hypot(tr.center[0] - pred[0], tr.center[1] - pred[1]) / diag
        except Exception as e:
            print(f'[HATA - TargetSelector._norm_dist] {e}')
            traceback.print_exc()
            return 1.0

    def _try_recover(self, tracks: list) -> Optional[object]:
        """
        ID degismesi durumunda eski hedefe en benzeyen takibi bulmaya calisir.

        Recovery stratejisi:
          1) Tum takiplerin tahmini hedefe olan uzakligini hesapla
          2) Uzaklik esigi asanlari ele
          3) IoU ve alan orani bazli benzerlik skoru hesapla
          4) Hem IoU hem uzaklik yetersizse o adayi da ele
          5) En yuksek skorlu adayi dondur

        Skor formulu:
            skor = 0.5 * (1 - uzaklik) + 0.3 * iou + 0.2 * alan_orani

        Parametreler:
            tracks : Aktif takip nesnelerinin listesi.

        Dondurur:
            En uygun takip nesnesi veya None (uygun aday bulunamadiginda).
        """
        try:
            # Tahmini kutuyu al (IoU hesabi icin)
            pred_bbox = self._predicted_bbox()
            best_track = None
            best_score = -1.0

            for tr in tracks:
                # Her aday icin tahmini hedefe olan normalize uzakligi hesapla
                dist = self._norm_dist(tr)

                # Uzaklik esigini asan adaylari ele (cok uzak, hedef olamaz)
                if dist > self.reacquire_dist_thresh:
                    continue

                # IoU hesapla (tahmini kutu ile adayin kutusu)
                iou = 0.0
                if pred_bbox is not None:
                    iou = self._iou(pred_bbox, list(tr.bbox))

                # Alan orani hesapla (boyut benzerligini olcer)
                if self._last_area > 0:
                    tr_area = float((tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1]))
                    # min/max orani: 1.0 = ayni boyut, 0'a yakin = cok farkli boyut
                    area_ratio = min(tr_area, self._last_area) / max(tr_area, self._last_area)
                else:
                    # Son alan bilgisi yok, varsayilan orta deger kullan
                    area_ratio = 0.5

                # Hem IoU hem uzaklik yetersizse bu adayi atla
                # IoU cok dusuk VE uzaklik esige yakin -> guvenilir degil
                if iou < self.reacquire_iou_thresh and dist > self.reacquire_dist_thresh * 0.6:
                    continue

                # Bilesik benzerlik skoru hesapla
                score = 0.5 * (1.0 - dist) + 0.3 * iou + 0.2 * area_ratio

                # En yuksek skoru takip et
                if score > best_score:
                    best_score = score
                    best_track = tr

            return best_track
        except Exception as e:
            print(f'[HATA - TargetSelector._try_recover] {e}')
            traceback.print_exc()
            return None

    def _score_and_select(self, tracks: list, w: int, h: int) -> Optional[object]:
        """
        Ilk kilitlenmede merkeze yakinlik, alan, guven ve onceki konuma yakinlik
        bazli skorlama yaparak en iyi hedefi secer.

        Skor formulu:
            skor = center_weight   * dist_score
                 + area_weight     * area_score
                 + conf_weight     * conf_score
                 + proximity_weight * prox_score

        dist_score : Cerceve merkezine yakinlik (1.0 = merkezde)
        area_score : Kutu alani (buyuk hedefler tercih edilir, maks 1.0)
        conf_score : Algilama guven skoru (0.0 - 1.0)
        prox_score : Son bilinen konuma yakinlik (ilk kilitlenmede 0)

        Parametreler:
            tracks : Aktif takip nesnelerinin listesi.
            w      : Goruntu genisligi (piksel).
            h      : Goruntu yuksekligi (piksel).

        Dondurur:
            En yuksek skorlu takip nesnesi veya None.
        """
        try:
            # Cerceve merkezini hesapla
            cx_frame = w / 2.0
            cy_frame = h / 2.0

            # Toplam cerceve alani (alan skorunu normalize etmek icin)
            frame_area = float(w * h)

            # Merkezden en uzak nokta mesafesi (normalizasyon icin)
            max_dist = math.hypot(cx_frame, cy_frame)

            best_track = None
            best_score = -1.0

            for tr in tracks:
                # Adayin merkezini al
                tcx, tcy = tr.center
                # Adayin kutu koordinatlarini al
                x1, y1, x2, y2 = tr.bbox

                # --- Merkeze yakinlik skoru ---
                # Cerceve merkezine olan uzaklik; yakin = yuksek skor
                dist = math.hypot(tcx - cx_frame, tcy - cy_frame)
                dist_score = 1.0 - (dist / max_dist) if max_dist > 0 else 0.0

                # --- Alan skoru ---
                # Kutu alani / cerceve alani * 20 (kucuk hedefleri de skor icerisine al)
                # Maks 1.0 ile sinirla (cok buyuk hedefler ekstra skor almasin)
                area_score = min((x2 - x1) * (y2 - y1) / frame_area * 20.0, 1.0)

                # --- Guven skoru ---
                # Algilayicinin bu takibe olan guveni (0.0 - 1.0)
                conf_score = float(tr.confidence)

                # --- Onceki konuma yakinlik skoru ---
                # Sadece daha once bir hedef gorulmusse anlamli olur
                prox_score = 0.0
                if self._last_center is not None:
                    d = math.hypot(tcx - self._last_center[0], tcy - self._last_center[1])
                    prox_score = 1.0 - min(d / max_dist, 1.0)

                # --- Agirlikli toplam skor ---
                score = (self.center_weight    * dist_score +
                         self.area_weight      * area_score +
                         self.conf_weight      * conf_score +
                         self.proximity_weight * prox_score)

                # En yuksek skorlu adayi takip et
                if score > best_score:
                    best_score = score
                    best_track = tr

            return best_track
        except Exception as e:
            print(f'[HATA - TargetSelector._score_and_select] {e}')
            traceback.print_exc()
            return None
