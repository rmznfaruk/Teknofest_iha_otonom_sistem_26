import asyncio
import time
import math
import cv2
import numpy as np
import os
import threading
import traceback
from detector import Detector
from mavsdk import System
from mavsdk.action import ActionError

# Linux Wayland/Qt uyarilarini ve font hatalarini gizlemek icin:
# os.environ["QT_QPA_PLATFORM"] = "xcb" # Linux (Raspberry Pi vs) ortaminda baslatiyorsaniz acabilirsiniz
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"

# main(yusuf).py içindeki GUI zaten index 0'daki kamerayı (cam_iha önizlemesi) kullanıyor.
# Tespit kamerası (payload/gimbal kamerası) FARKLI bir fiziksel kameraysa index'i ona göre ayarlayın.
# Tek kamera varsa, main(yusuf).py'deki self.cap ile aynı index'i kullanmak ikinci bir
# cv2.VideoCapture açılmasına ve donanım çakışmasına sebep olur.
TESPIT_KAMERA_INDEX = 1

# =====================================================================
# --- PAYLAŞILAN VERİ SINIFI (KAMERA VE OTOPİLOT ARASI) ---
# =====================================================================
class PaylasilanVeri:
    def __init__(self):
        self.irtifa = 0.0
        self.abs_irtifa = 0.0
        self.pitch_rad = 0.0
        self.lat = 0.0
        self.lon = 0.0
        self.heading = 0.0
        self.hedef_bulundu = False
        self.acil_cikis = False # q tuşu ile güvenli çıkış veya failsafe
        
        # Köprü senaryosu değişkenleri
        self.kopru_pususunda = False
        self.kopru_bekleme_suresi = 0
        self.kopru_baslangic_zamani = 0

veri = PaylasilanVeri()

# =====================================================================
# --- TELEMETRİ GÜNCELLEME (MAVSDK ASYNC) ---
# =====================================================================
async def get_telemetry(iha):
    asyncio.create_task(update_position(iha))
    asyncio.create_task(update_attitude(iha))

async def update_position(iha):
    try:
        async for pos in iha.telemetry.position():
            veri.irtifa = pos.relative_altitude_m
            veri.abs_irtifa = pos.absolute_altitude_m
            veri.lat = pos.latitude_deg
            veri.lon = pos.longitude_deg
    except Exception as e:
        print(f"[TELEMETRİ HATASI] update_position çalışırken hata: {e}")
        traceback.print_exc()

async def update_attitude(iha):
    try:
        async for euler in iha.telemetry.attitude_euler():
            veri.pitch_rad = math.radians(euler.pitch_deg)
            veri.heading = euler.yaw_deg
    except Exception as e:
        print(f"[TELEMETRİ HATASI] update_attitude çalışırken hata: {e}")
        traceback.print_exc()

# =====================================================================
# --- GPS VE MESAFE YARDIMCI FONKSİYONLARI ---
# =====================================================================
def gps_offset(lat, lon, x_offset_m, y_offset_m, heading_deg):
    R = 6378137.0
    heading_rad = math.radians(heading_deg)
    d_north = x_offset_m * math.cos(heading_rad) - y_offset_m * math.sin(heading_rad)
    d_east = x_offset_m * math.sin(heading_rad) + y_offset_m * math.cos(heading_rad)
    lat_new = lat + math.degrees(d_north / R)
    lon_new = lon + math.degrees(d_east / (R * math.cos(math.radians(lat))))
    return lat_new, lon_new

def distance_between(lat1, lon1, lat2, lon2):
    R = 6371e3
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(delta_lambda/2.0)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

async def bekle_ve_kontrol_et(iha, hedef_lat, hedef_lon, timeout=25.0):
    try:
        baslangic_zamani = time.time()
        while True:
            if veri.hedef_bulundu or veri.kopru_pususunda or veri.acil_cikis:
                return False 
                
            if time.time() - baslangic_zamani > timeout:
                print("[UYARI] Hedefe varış zaman aşımına uğradı (Timeout). Sonraki hedefe geçiliyor.")
                return True
                
            dist = distance_between(veri.lat, veri.lon, hedef_lat, hedef_lon)
            
            if dist < 2.5: 
                await asyncio.sleep(0.3)
                return True
            await asyncio.sleep(0.5)
    except Exception as e:
        print(f"[HATA] bekle_ve_kontrol_et sırasında bir hata oluştu: {e}")
        traceback.print_exc()
        return False

# =====================================================================
# --- ZİGZAG OTONOM UÇUŞ GÖREVİ (MAVSDK) ---
# =====================================================================
async def tarama_gorevi(iha):
    """
    Zigzag tarama görevi.
    NOT: Kalkış (arm/takeoff/tırmanma) artık burada YAPILMAZ — bunu Yusuf'un
    pistten_otonom_kalkis() fonksiyonu zaten yapıyor ve asama_bir_iha içinde bu
    fonksiyondan önce çağrılıyor. Bu fonksiyon, İHA zaten havada ve tarama
    irtifasındayken çağrılmalıdır. RTL ve iniş bekleme mantığı ise
    eve_donus_ve_inis() fonksiyonuna ayrılmıştır.
    """
    try:
        print(">> İHA tarama irtifasında, zigzag tarama başlıyor...")

        # --- TELEMETRİ HAZIR MI KONTROLÜ ---
        # get_telemetry() çağrıldıktan sonra ilk telemetri paketi gelene kadar
        # veri.lat/lon/abs_irtifa hâlâ 0.0 olabilir (MAVSDK'dan ilk paket gecikmesi).
        # Bu yüzden ilk gerçek GPS örneği gelene kadar kısa süreli bekliyoruz.
        telemetri_bekleme_sayaci = 0
        while veri.lat == 0.0 and veri.lon == 0.0 and telemetri_bekleme_sayaci < 20:
            if veri.acil_cikis:
                raise Exception("Telemetri beklenirken kullanıcı tarafından görev iptal edildi.")
            await asyncio.sleep(0.25)
            telemetri_bekleme_sayaci += 1

        if veri.lat == 0.0 and veri.lon == 0.0:
            raise Exception("5sn içinde telemetri verisi alınamadı (lat/lon hâlâ 0.0)! Tarama güvenli değil.")

        # Tarama irtifası olarak İHA'nın o anki (kalkıştan gelen) irtifası kullanılır
        hedef_abs_irtifa = veri.abs_irtifa

        alan_genislik = 30.0
        alan_uzunluk = 100.0
        adim_mesafesi = 5.0
        
        katedilen_uzunluk = 0.0
        yon_y = -1 
        mevcut_y_offset = 0.0
        
        baslangic_lat = veri.lat
        baslangic_lon = veri.lon
        baslangic_heading = veri.heading

        durum = "YATAY_GIT" 
        hedef_lat, hedef_lon = None, None

        while katedilen_uzunluk < alan_uzunluk:
            if veri.acil_cikis: break
            
            # --- KÖPRÜ PUSU KONTROLÜ ---
            if veri.kopru_pususunda:
                print(">> [BİLGİ] Köprü tespit edildi! Pusu için LOITER (Hold) moduna geçiliyor...")
                await iha.action.hold()
                
                while veri.kopru_pususunda and not veri.hedef_bulundu and not veri.acil_cikis:
                    await asyncio.sleep(0.5)
                
                if veri.acil_cikis: break
                    
                if not veri.hedef_bulundu:
                    print(">> [BİLGİ] Pusu süresi doldu. Yarım bırakılan hedefe geri dönülüyor...")
                    if hedef_lat is not None and hedef_lon is not None:
                        await iha.action.goto_location(hedef_lat, hedef_lon, hedef_abs_irtifa, 0)
                        tamamlandi = await bekle_ve_kontrol_et(iha, hedef_lat, hedef_lon)
                        if veri.acil_cikis or veri.hedef_bulundu: break
                        if not tamamlandi: continue 
                        
                        if durum == "YATAY_GIT": durum = "ILERI_GIT"
                        else: durum = "YATAY_GIT"; yon_y *= -1
                    continue

            if veri.hedef_bulundu:
                print(">> HEDEF BULUNDU! Tarama iptal ediliyor.")
                break
                
            # DURUM 1: YATAY TARAMA
            if durum == "YATAY_GIT":
                mevcut_y_offset += alan_genislik * yon_y
                hedef_lat, hedef_lon = gps_offset(baslangic_lat, baslangic_lon, katedilen_uzunluk, mevcut_y_offset, baslangic_heading)
                yon_metni = 'Sola' if yon_y == -1 else 'Saga'
                print(f"   Yatay tarama: {yon_metni} gidiliyor ({alan_genislik}m)")
                
                await iha.action.goto_location(hedef_lat, hedef_lon, hedef_abs_irtifa, 0)
                tamamlandi = await bekle_ve_kontrol_et(iha, hedef_lat, hedef_lon)
                
                if veri.acil_cikis: break
                if not tamamlandi: continue 
                if veri.hedef_bulundu: break
                
                durum = "ILERI_GIT" 

            # DURUM 2: İLERİ ADIM ATMA
            elif durum == "ILERI_GIT":
                katedilen_uzunluk += adim_mesafesi
                hedef_lat, hedef_lon = gps_offset(baslangic_lat, baslangic_lon, katedilen_uzunluk, mevcut_y_offset, baslangic_heading)
                print(f"   Ileri gecis: On seride geciliyor ({adim_mesafesi}m)")
                
                await iha.action.goto_location(hedef_lat, hedef_lon, hedef_abs_irtifa, 0)
                tamamlandi = await bekle_ve_kontrol_et(iha, hedef_lat, hedef_lon)
                
                if veri.acil_cikis: break
                if not tamamlandi: continue

                yon_y *= -1 
                durum = "YATAY_GIT" 

        # Tarama döngüsü bitti (alan tarandı / hedef bulundu / acil çıkış).
        # RTL ve iniş işlemleri artık eve_donus_ve_inis() içinde, asama_uc_bitis'te çağrılır.

    except Exception as e:
        print(f"[KRİTİK HATA] tarama_gorevi iptal oldu: {e}")
        traceback.print_exc()
        veri.acil_cikis = True
        try:
            print(">> [FAILSAFE] Sistem kurtarma başlatıldı! Acil RTL komutu gönderiliyor...")
            await iha.action.return_to_launch()
        except Exception as e_rtl:
            print(f">> [FAILSAFE HATASI] RTL bile gönderilemedi: {e_rtl}")
            traceback.print_exc()


async def eve_donus_ve_inis(iha):
    """
    RTL (Return To Launch) + tekerlek yere değene kadar bekleme.
    NOT: Bu fonksiyon eski ucus_gorevi'nin "DÖNGÜ SONU İŞLEMLERİ VE İNİŞ" bloğudur,
    asama_uc_bitis() tarafından çağrılmak üzere ayrılmıştır.
    """
    try:
        if veri.acil_cikis:
            print(">> KULLANICI İPTALİ VEYA HATA. Güvenli çıkış için RTL moduna geçiliyor.")
            await iha.action.return_to_launch()
        elif veri.hedef_bulundu:
            print(">> HEDEF BULUNDU! RTL moduna (Kalkış Noktasına) dönülüyor...")
            await iha.action.return_to_launch()
        else:
            print(">> Tarama görevi başarıyla tamamlandı. RTL moduna geçiliyor.")
            await iha.action.return_to_launch()

        print(">> İHA'nın yere tekerlek koyması (Touchdown) bekleniyor...")
        async for in_air in iha.telemetry.in_air():
            if not in_air:
                print(">> İHA BAŞARIYLA YERE İNDİ, GÖREV TAMAMLANDI.")
                break
            await asyncio.sleep(1)
    except Exception as e:
        print(f"[KRİTİK HATA] eve_donus_ve_inis iptal oldu: {e}")
        traceback.print_exc()

# =====================================================================
# --- GÖRÜNTÜ İŞLEME VE DEDEKTÖRLER ---
# =====================================================================
class GriTonSekilDedektoru:
    def __init__(self, hedef_gri_degeri=80, gri_toleransi=80, minimum_alan=5000):
        self.hedef_gri_degeri = hedef_gri_degeri
        self.gri_toleransi = gri_toleransi
        self.minimum_alan = minimum_alan

    def frame_isle(self, frame):
        hedef_bulundu_mu = False
        hedef_merkez_y = None
        en_iyi_fark = float('inf')
        
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bulaniklilastirilmis = cv2.GaussianBlur(gray_frame, (9, 9), 0)
        kenarlar = cv2.Canny(bulaniklilastirilmis, 45, 140)
        
        contours, _ = cv2.findContours(kenarlar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            alan = cv2.contourArea(contour)
            if alan < self.minimum_alan: continue

            epsilon = 0.04 * cv2.arcLength(contour, True)
            yaklasik_sekil = cv2.approxPolyDP(contour, epsilon, True)

            if 4 <= len(yaklasik_sekil) <= 8:
                rect = cv2.minAreaRect(contour)
                dikdortgen_alani = rect[1][0] * rect[1][1]
                dikdortgensellik_orani = alan / dikdortgen_alani if dikdortgen_alani > 0 else 0

                x, y, w, h = cv2.boundingRect(yaklasik_sekil)
                yuzde_metni = f"%{int(dikdortgensellik_orani * 100)}"

                if dikdortgensellik_orani >= 0.75:
                    maske = np.zeros(gray_frame.shape, dtype=np.uint8)
                    cv2.drawContours(maske, [contour], -1, 255, -1)
                    ortalama_deger = cv2.mean(gray_frame, mask=maske)[0]
                    fark = abs(ortalama_deger - self.hedef_gri_degeri)
                    
                    if fark <= self.gri_toleransi:
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        y_pos = max(y - 10, 20)
                        cv2.putText(frame, f"Ton: {int(ortalama_deger)} | D: {yuzde_metni}", (x, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        if fark < en_iyi_fark:
                            en_iyi_fark = fark
                            hedef_bulundu_mu = True
                            hedef_merkez_y = y + (h / 2)
                    else:
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        y_pos = max(y - 10, 20)
                        cv2.putText(frame, f"Ton: {int(ortalama_deger)} | D: {yuzde_metni}", (x, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    y_pos = max(y - 10, 20)
                    cv2.putText(frame, f"Yamuk/Bozuk | D: {yuzde_metni}", (x, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return frame, hedef_bulundu_mu, hedef_merkez_y

class BridgeDetector:
    def __init__(self):
        self.kopru_tespit_edildi_mi = False

    def detect_bridge(self, frame):
        is_bridge = False 
        estimated_time = 0
        return is_bridge, estimated_time

class DistanceCalculator:
    def __init__(self, mount_angle, vfov):
        self.mount_angle_rad = math.radians(mount_angle)
        self.vfov = vfov

    def calculate_slant_range(self, current_alt, current_pitch_rad, target_y, resolution_h):
        delta_y = target_y - (resolution_h / 2)
        angle_offset_y = math.radians(delta_y * (self.vfov / resolution_h))
        total_angle_rad = self.mount_angle_rad + current_pitch_rad + angle_offset_y

        if abs(math.cos(total_angle_rad)) < 0.05: return float('inf')
        if current_alt <= 0.1: return 0.0
        return abs(current_alt / math.cos(total_angle_rad))

    def calculate_target_gps(self, uav_lat, uav_lon, uav_heading, slant_range, uav_alt):
        if slant_range == float('inf') or slant_range == 0.0: return 0.0, 0.0
        R = 6378137.0
        ground_distance = math.sqrt(max(0, slant_range**2 - uav_alt**2))
        lat1 = math.radians(uav_lat)
        lon1 = math.radians(uav_lon)
        heading_rad = math.radians(uav_heading)
        lat2 = math.asin(math.sin(lat1) * math.cos(ground_distance / R) +
                         math.cos(lat1) * math.sin(ground_distance / R) * math.cos(heading_rad))
        lon2 = lon1 + math.atan2(math.sin(heading_rad) * math.sin(ground_distance / R) * math.cos(lat1),
                                 math.cos(ground_distance / R) - math.sin(lat1) * math.sin(lat2))
        return math.degrees(lat2), math.degrees(lon2)

def save_target_gps(lat, lon, distance):
    if lat == 0.0 and lon == 0.0: return
    dosya_adi = os.path.abspath("tespit_edilen_hedefler.txt")
    zaman = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(dosya_adi, "a", encoding="utf-8") as f:
        f.write(f"[{zaman}] Hedef Bulundu! Mesafe: {distance:.2f}m -> Konum: Enlem: {lat:.6f}, Boylam: {lon:.6f}\n")

# =====================================================================
# --- KAMERA VE TESPİT DÖNGÜSÜ (Ayrı İş Parçacığı) ---
# =====================================================================
class KareIsleyici:
    """
    Tek bir karede köprü tespiti + levha tespiti + mesafe/GPS hesaplama mantığı.
    NOT: Bu sınıf, eski kamera_dongusu() fonksiyonunun döngü içi (per-frame) kısmının
    aynısıdır; tek fark, kendi kamerasını açmak yerine dışarıdan (örn. GUI'nin zaten
    okuduğu frame'i) almasıdır. Böylece tek kamera, tek VideoCapture ile hem GUI
    önizlemesi hem de tespit aynı frame üzerinden yapılabilir.
    """
    def __init__(self, weights="iha_levha_best.pt", device="auto", conf=0.35, iou=0.45, imgsz=640):
        print(f"[IHA] YOLO Modeli Yukleniyor: {weights}")
        self.dedektor = Detector(weights=weights, device=device, confidence=conf, iou=iou, image_size=imgsz, classes=None)
        self.kopru_dedektoru = BridgeDetector()
        self.hesaplayici = DistanceCalculator(mount_angle=0, vfov=45)
        self.ardisik_tespit_sayisi = 0

    def isle_kare(self, frame):
        """Bir frame işler, (islenmis_frame, bulundu_mu) döner."""
        # --- KÖPRÜ TESPİT VE PUSU MANTIĞI ---
        if not veri.kopru_pususunda:
            is_bridge, wait_time = self.kopru_dedektoru.detect_bridge(frame)
            if is_bridge:
                print(f"\n[!!!] KÖPRÜ TESPİT EDİLDİ! Pusuya yatılıyor. Bekleme: {wait_time}sn")
                veri.kopru_pususunda = True
                veri.kopru_bekleme_suresi = wait_time
                veri.kopru_baslangic_zamani = time.time()
        else:
            gecen_sure = time.time() - veri.kopru_baslangic_zamani
            if gecen_sure >= veri.kopru_bekleme_suresi:
                print(f"\n[TIMEOUT] {veri.kopru_bekleme_suresi}sn doldu. Araç çıkmadı! Taramaya dönülüyor.")
                veri.kopru_pususunda = False

        # --- NORMAL LEVHA TESPITI (YOLO) ---
        detections = self.dedektor.detect(frame)
        bulundu_mu = False
        hedef_merkez_y = None
        islenmis_frame = frame.copy()
        
        if detections and len(detections) > 0:
            # En yuksek confidence skoruna sahip tespit alinir
            best_det = max(detections, key=lambda x: x["confidence"])
            x1, y1, x2, y2 = best_det["bbox"]
            conf = best_det["confidence"]
            cls = best_det["class_id"]
            
            # Ekrana kutu ciz
            cv2.rectangle(islenmis_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(islenmis_frame, f"Levha: {conf:.2f}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            bulundu_mu = True
            hedef_merkez_y = (y1 + y2) / 2

        if bulundu_mu and hedef_merkez_y is not None:
            self.ardisik_tespit_sayisi += 1
            if self.ardisik_tespit_sayisi >= 3 and not veri.hedef_bulundu:
                frame_height = islenmis_frame.shape[0]
                mesafe = self.hesaplayici.calculate_slant_range(veri.irtifa, veri.pitch_rad, hedef_merkez_y, frame_height)
                hedef_lat, hedef_lon = self.hesaplayici.calculate_target_gps(veri.lat, veri.lon, veri.heading, mesafe, veri.irtifa)

                save_target_gps(hedef_lat, hedef_lon, mesafe)
                print(f"\n[!!!] HEDEF SABİTLENDİ VE KAYDEDİLDİ. RTL EMRİ VERİLİYOR! Mesafe: {mesafe:.1f}m")
                veri.hedef_bulundu = True

            if veri.hedef_bulundu:
                cv2.putText(islenmis_frame, "HEDEF BULUNDU - RTL", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            self.ardisik_tespit_sayisi = 0

        mod_metni = "PUSU (LOITER)" if veri.kopru_pususunda else "TARAMA"
        cv2.putText(islenmis_frame, f"MOD: {mod_metni}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(islenmis_frame, f"Alt: {veri.irtifa:.1f}m", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return islenmis_frame, bulundu_mu


def kamera_dongusu():
    """
    BAĞIMSIZ ÇALIŞTIRMA İÇİN (örn. main() ile test): kendi kamerasını açar,
    KareIsleyici ile her kareyi işler. GUI entegrasyonunda bu fonksiyon
    KULLANILMAZ; GUI kendi okuduğu frame'i doğrudan KareIsleyici.isle_kare()'ye verir.
    """
    kamera = cv2.VideoCapture(TESPIT_KAMERA_INDEX)
    if not kamera.isOpened():
        print("[KRİTİK HATA] Kamera donanımına ulaşılamadı (Bağlantı koptu veya yanlış index)! Güvenli çıkış başlatılıyor.")
        veri.acil_cikis = True
        return

    isleyici = KareIsleyici()
    print(">> Kamera sistemi ve hedef tespiti aktif.")

    try:
        while True:
            if veri.acil_cikis:
                print("\n[BİLGİ] Acil çıkış sinyali alındı. Kamera döngüsü durduruluyor...")
                break

            basarili_mi, frame = kamera.read()
            if not basarili_mi:
                print("[UYARI] Kameradan anlık kare alınamadı.")
                time.sleep(0.1)
                continue

            isleyici.isle_kare(frame)

            # NOT: Ayrı bir cv2.imshow penceresi açılmıyor; PyQt arayüzü görüntüyü
            # zaten kendi cam_iha QLabel'inde gösteriyor. Çıkış artık 'q' tuşu değil,
            # GUI'deki Kill (acil durum) butonu üzerinden veri.acil_cikis ile tetiklenir.
    except KeyboardInterrupt:
        print("\n[BİLGİ] KeyboardInterrupt algılandı. Güvenli çıkış başlatılıyor...")
        veri.acil_cikis = True
    except Exception as e:
        print(f"[KAMERA HATASI] kamera_dongusu içinde beklenmedik hata: {e}")
        traceback.print_exc()
        veri.acil_cikis = True
    finally:
        kamera.release()
        cv2.destroyAllWindows()

# =====================================================================
# --- ANA ÇALIŞTIRMA DOSYASI ---
# =====================================================================
async def main():
    try:
        baglanti_adresi = os.environ.get("IHA_BAGLANTI", "serial:///dev/ttyUSB0:57600")
        print(f">> MAVSDK bağlantısı kuruluyor ({baglanti_adresi})...")
        
        iha = System()
        await iha.connect(system_address=baglanti_adresi)

        print(">> İHA bekleniyor...")
        async for state in iha.core.connection_state():
            if state.is_connected:
                print(">> İHA ile DONANIMSAL bağlantı kuruldu!")
                break

        await get_telemetry(iha)
        threading.Thread(target=kamera_dongusu, daemon=True).start()
        await tarama_gorevi(iha)
        await eve_donus_ve_inis(iha)
    except Exception as e:
        print(f"[ANA DÖNGÜ HATASI] main() içinde kritik bir hata meydana geldi: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())



