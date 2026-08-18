"""
mission_controller.py
---------------------
Teknofest 2026 - Gorev kontrolcusu.

Pixhawk MAVLink baglantisi, GUIDED komutlari, hover, LAND ve acil durum kodlari.

Sorumluluklar:
  - ArduPilot GUIDED mod kontrolu (pymavlink)
  - Hedefi merkezde tutmak icin velocity komutu
  - Guvenli inis (LAND)
  - Acil durum yonetimi (RC kaybi, dusuk batarya, frame kaybi)
  - Durum makinesi: IDLE -> TRACKING -> CENTERING -> LANDING -> EMERGENCY
  - Kopru modu (bridge mode): Dis sistemlerle entegrasyon icin
  - Kademeli failsafe: Frame kaybi arttikca hover -> arama -> RTL/LAND
  - GPS geofence: Ev noktasindan uzaklasma kontrolu
  - Velocity timeout: Komut gelmezse otomatik hover

Baglanti: USB FTDI /dev/ttyUSB0
"""

import threading
import time
import math
import traceback
from enum import Enum, auto
from typing import Optional

# ── pymavlink Import Kontrolu ────────────────────────────────────────────────
# pymavlink kutuphanesi yuklu degilse, kod simulasyon modunda calisir.
# Bu sayede gelistirme ortaminda Pixhawk olmadan test yapilabilir.
try:
    from pymavlink import mavutil
    MAVLINK_OK = True
except ImportError:
    MAVLINK_OK = False
    print("[Mission] UYARI: pymavlink yuklu degil. Simulasyon modunda calisir.")


# ─── Durum Makinesi ───────────────────────────────────────────────────────────
# Gorev durumlarini tanimlayan enum sinifi.
# Her durum drone'un o anki davranisini belirler.
# Gecisler: IDLE -> TRACKING -> CENTERING -> LANDING veya EMERGENCY

class MissionState(Enum):
    """
    Drone gorev durum makinesi.
    Her durum, drone'un o anki gorev asamasini temsil eder.
    Durum gecisleri set_state() metodu ile yapilir.
    """
    IDLE       = auto()   # Beklemede, komut bekleniyor - motorlar hazir ama islem yok
    TRACKING   = auto()   # Hedef var, drone hover ediyor - kamera hedefi goruyor
    CENTERING  = auto()   # PID aktif, hedefi merkeze aliyor - velocity komutlari gonderiliyor
    LANDING    = auto()   # Guvenli inis sureci - LAND modu aktif
    EMERGENCY  = auto()   # Acil durum - LAND komutu verildi, tum islemler durduruldu
    AVOIDING   = auto()   # Engelden kacinma modu aktif
    NAVIGATING = auto()   # Belirli bir GPS koordinatina dogru ucuyor


# ─── Ana Kontrolcu ────────────────────────────────────────────────────────────

class MissionController:
    """
    ArduPilot GUIDED mod uzerinden drone kontrolu.

    Bu sinif Pixhawk ile MAVLink uzerinden haberlesen ana gorev kontrolcusudur.
    Telemetri verilerini okur, velocity komutlari gonderir, guvenlik kontrollerini
    yapar ve acil durumlarda otomatik inis baslatir.

    Ozellikler:
        - Thread-safe telemetri erisimi (self._lock ile korunur)
        - Kademeli failsafe sistemi (hover -> arama -> RTL/LAND)
        - GPS geofence korumasi (ev noktasindan uzaklasma kontrolu)
        - Kopru modu destegi (dis sistemlerle entegrasyon)
        - Velocity timeout korumasi (komut gelmezse otomatik hover)

    Kullanim:
        mc = MissionController(port="/dev/ttyUSB0", baud=57600)
        mc.start()
        mc.set_velocity(vx, vy, vz)   # m/s, NED koordinat
        mc.land()
        mc.stop()
    """

    # ── Guvenlik Esikleri ─────────────────────────────────────────────────────
    # Bu sabitler ucus guvenligini belirleyen kritik degerlerdir.
    # Degistirilmeden once tum senaryolar test edilmelidir.
    MIN_ALT_M          = 2.0    # Bu irtifanin altinda inis baslar (metre)
    MAX_ALT_M          = 50.0   # Bu irtifanin uzerinde acil RTL (metre)
    LOW_BATTERY_PCT    = 20.0   # Batarya yuzdesi esigi (yuzde)
    MAX_FRAME_LOST     = 90     # Bu kadar frame kaybolursa hover (adet)
    HEARTBEAT_TIMEOUT  = 5.0    # Heartbeat kesilirse acil durum (saniye)
    VELOCITY_TIMEOUT   = 0.5    # Velocity komutu yenileme suresi (saniye)

    # ── GPS Geofence Sabitleri ────────────────────────────────────────────────
    # Drone'un ev noktasindan maksimum uzaklasma yaricapi.
    # Bu mesafe asilirsa acil durum tetiklenir ve drone inis yapar.
    GEOFENCE_RADIUS_M  = 200.0  # Ev noktasindan maksimum uzaklik (metre)

    def __init__(
        self,
        port: str  = "/dev/ttyUSB0",
        baud: int  = 57600,
        target_alt: float = 10.0,
        velocity_frame: str = "BODY_OFFSET_NED",
    ):
        """
        Pixhawk baglanti, telemetri ve gorev durumu hafizasini hazirlar.

        Bu constructor tum ic degiskenleri baslatir ama Pixhawk'a baglanmaz.
        Baglanti icin start() metodu ayrica cagrilmalidir.

        Args:
            port: Pixhawk seri port adresi (ornek: /dev/ttyUSB0 veya COM3)
            baud: Seri haberlesme hizi (varsayilan: 57600 baud)
            target_alt: Hedef ucus irtifasi metre cinsinden
            velocity_frame: Hiz komutu referans cercevesi (BODY_OFFSET_NED varsayilan)
        """
        try:
            # Baglanti parametrelerini kaydet
            # Bu degerler _telemetry_loop icerisinde kullanilacak
            self.port       = port
            self.baud       = baud
            self.target_alt = target_alt
            self.velocity_frame = velocity_frame

            # MAVLink baglanti nesnesi - start() cagirilana kadar None
            self._conn      = None

            # Thread guvenlik kilidi - tum paylasilan verilere erisimi korur
            # Telemetri, durum degisiklikleri ve frame sayaci bu kilit ile korunur
            self._lock      = threading.Lock()

            # Thread kontrol degiskenleri
            self._running   = False   # True oldugunda telemetri dongusu calisir
            self._thread    = None    # Telemetri okuma thread referansi

            # Gorev durumu - baslangicta IDLE (beklemede)
            self.state: MissionState = MissionState.IDLE

            # ── Telemetri Verileri (thread-safe) ──────────────────────────────────
            # Bu sozluk Pixhawk'tan gelen tum telemetri bilgilerini tutar.
            # Her erisimde self._lock kullanilmalidir.
            self._telem = {
                "lat": 0.0,           # Enlem (derece, WGS84)
                "lon": 0.0,           # Boylam (derece, WGS84)
                "alt_msl": 0.0,       # Deniz seviyesinden irtifa (metre)
                "alt_rel": 0.0,       # Kalkis noktasindan goreceli irtifa (metre)
                "heading": 0.0,       # Bas acisi (derece, 0-360)
                "groundspeed": 0.0,   # Yer hizi (m/s)
                "roll": 0.0,          # Yuvarlanma acisi (derece)
                "pitch": 0.0,         # Yunuslama acisi (derece)
                "battery_pct": 100.0, # Batarya doluluk orani (yuzde, 0-100)
                "armed": False,       # Motor arm durumu (True = motorlar aktif)
                "mode": "",           # Aktif ucus modu (GUIDED, LAND, vb.)
                "connected": False,   # MAVLink baglanti durumu
                "last_heartbeat": 0.0,# Son heartbeat mesajinin zamani (perf_counter)
            }

            # ── Acil Durum Degiskenleri ───────────────────────────────────────────
            # Acil durum sebebi ve frame kayip sayaci
            self._emergency_reason: str = ""
            self._frame_lost_count: int = 0  # Thread-safe: _lock ile korunur

            # ── Son Velocity Komutu Zamani ────────────────────────────────────────
            # CENTERING durumunda velocity komutu gelmezse otomatik hover icin
            self._last_vel_cmd: float = 0.0

            # ── Kopru Modu (Bridge Mode) ─────────────────────────────────────────
            # Kopru modu aktifken, dis bir sistem (ornegin GCS veya yapay zeka)
            # drone'u dogrudan kontrol eder. Yerel otonom davranislar devre disi kalir.
            self._bridge_mode: bool = False

            # Kopru arama durumu
            self._bridge_search_state = 0 # 0: Yok, 1: Cikis, 2: Giris, 3: Yukselmis
            self._bridge_timer = 0.0

            # ── GPS Ev Noktasi (Home Position) ────────────────────────────────────
            # Ilk gecerli GPS konumu ev noktasi olarak kaydedilir.
            # Geofence kontrolu bu noktaya gore yapilir.
            self._home_lat: Optional[float] = None   # Ev noktasi enlemi
            self._home_lon: Optional[float] = None   # Ev noktasi boylami
            
            # ── GPS Geofence (Kutu Alan) Sınırları ────────────────────────────────
            self._fence_active: bool = False
            self._fence_lat_min: float = 0.0
            self._fence_lat_max: float = 0.0
            self._fence_lon_min: float = 0.0
            self._fence_lon_max: float = 0.0

            # Baslatma mesaji - kullaniciya kontrolcu durumunu bildirir
            print(f"[Mission] Kontrolcu olusturuldu: {port} @ {baud}")

        except Exception as e:
            print(f"[HATA - MissionController.__init__] {e}")
            traceback.print_exc()
            raise

    # ── Public API ────────────────────────────────────────────────────────────
    # Dis katmanlar (tracker, main loop) tarafindan cagrilan genel metodlar.

    def start(self) -> None:
        """
        Pixhawk telemetrisini okumak icin MAVLink thread'ini baslatir.

        pymavlink yuklu degilse simulasyon modunda calisir ve thread baslatmaz.
        Thread daemon modunda calisir, ana program kapaninca otomatik durur.
        """
        try:
            # pymavlink yoksa thread baslatmadan geri don
            if not MAVLINK_OK:
                print("[Mission] pymavlink yok - simulasyon modu.")
                return

            # Dongu kontrol bayragi - True oldugu surece telemetri okunur
            self._running = True

            # Daemon thread: ana program kapaninca otomatik sonlanir
            # _telemetry_loop fonksiyonu surekli Pixhawk mesajlarini okur
            self._thread = threading.Thread(target=self._telemetry_loop, daemon=True)
            self._thread.start()
            print("[Mission] Telemetri thread baslatildi.")

        except Exception as e:
            print(f"[HATA - MissionController.start] {e}")
            traceback.print_exc()

    def stop(self) -> None:
        """
        Thread'i durdurur ve baglantıyi kapatir.

        Oncelikle _running bayragi False yapilir, telemetri dongusu durur.
        Sonra thread join ile beklenir ve MAVLink baglantisi kapatilir.
        """
        try:
            # Dongu kontrol bayragini kapat - telemetri dongusu duracak
            self._running = False

            # Thread'in sonlanmasini bekle (maksimum 3 saniye)
            if self._thread:
                self._thread.join(timeout=3.0)

            # MAVLink baglantisini guvenli sekilde kapat
            if self._conn:
                try:
                    self._conn.close()
                except Exception:
                    pass  # Kapatma hatalari yoksayilir, zaten durduruluyor

            print("[Mission] Durduruldu.")

        except Exception as e:
            print(f"[HATA - MissionController.stop] {e}")
            traceback.print_exc()

    def get_telemetry(self) -> dict:
        """
        Pixhawk'tan gelen son telemetri bilgisini guvenli sekilde dondurur.

        Thread-safe: self._lock kullanilarak telemetri sozlugunun bir kopyasi
        olusturulur. Bu sayede diger thread'ler telemetriyi guncellerken
        okuma yapilabilir.

        Returns:
            dict: Telemetri verilerinin bir kopyasi (lat, lon, alt, vb.)
        """
        try:
            # Kilit altinda sozlugun kopyasini al - thread guvenli erisim
            with self._lock:
                return dict(self._telem)
        except Exception as e:
            print(f"[HATA - MissionController.get_telemetry] {e}")
            traceback.print_exc()
            return {}

    def wait_until_connected(self, timeout: float = 20.0) -> bool:
        """
        Gercek ucus baslamadan once Pixhawk heartbeat bekler.

        Belirtilen sure icerisinde Pixhawk'tan heartbeat mesaji gelene kadar
        bekler. Baglanti kurulamazsa False doner.

        Args:
            timeout: Maksimum bekleme suresi (saniye, varsayilan: 20.0)

        Returns:
            bool: True = baglanti kuruldu, False = zaman asimi
        """
        try:
            # Zaman asimi hesapla - deadline'a kadar bekle
            deadline = time.perf_counter() + timeout

            # Her 100ms'de bir baglanti durumunu kontrol et
            while time.perf_counter() < deadline:
                if self.get_telemetry().get("connected"):
                    return True  # Baglanti kuruldu, basarili don
                time.sleep(0.1)

            return False  # Zaman asimi - baglanti kurulamadi

        except Exception as e:
            print(f"[HATA - MissionController.wait_until_connected] {e}")
            traceback.print_exc()
            return False

    def set_state(self, state: MissionState) -> None:
        """
        Gorev durumunu degistirir; ekrandaki gorev akisini belirler.

        Ayni duruma tekrar gecis yapilmaz (gereksiz log onlenir).
        Durum degisikligi thread-safe olarak self._lock altinda yapilir.

        Args:
            state: Yeni gorev durumu (MissionState enum degeri)
        """
        try:
            # Kilit altinda durum degisikligini yap
            with self._lock:
                # Eger zaten bu durumdaysak, tekrar gecis yapma
                if self.state == state:
                    return
                self.state = state

            # Durum degisikligini konsola logla
            print(f"[Mission] Durum: {state.name}")

        except Exception as e:
            print(f"[HATA - MissionController.set_state] {e}")
            traceback.print_exc()

    def notify_frame_lost(self) -> None:
        """
        Hedef gorulemeyen her frame'de kayip sayacini artirir.

        Thread-safe: self._lock kullanilarak sayac arttirilir.
        Birden fazla thread ayni anda bu metodu cagirrsa veri bozulmasi olmaz.
        Kayip sayaci check_safety() icerisinde kademeli failsafe icin kontrol edilir.
        """
        try:
            # Kilit altinda sayac artir - race condition onlenir
            with self._lock:
                self._frame_lost_count += 1
        except Exception as e:
            print(f"[HATA - MissionController.notify_frame_lost] {e}")
            traceback.print_exc()

    def notify_frame_found(self) -> None:
        """
        Hedef tekrar gorulunce kayip sayacini sifirlar.

        Thread-safe: self._lock kullanilarak sayac sifirlanir.
        Hedef tekrar gorulunce tum failsafe seviyeleri sifirlanir.
        """
        try:
            # Kilit altinda sayaci sifirla - hedef tekrar goruldu
            with self._lock:
                self._frame_lost_count = 0
        except Exception as e:
            print(f"[HATA - MissionController.notify_frame_found] {e}")
            traceback.print_exc()

    @property
    def frame_lost_count(self) -> int:
        """
        Hedefin kac frame'dir kayip oldugunu verir.

        Thread-safe: self._lock kullanilarak sayac okunur.
        Dis katmanlar bu degeri kullanarak UI guncelleyebilir.

        Returns:
            int: Arka arkaya kaybedilen frame sayisi
        """
        try:
            # Kilit altinda sayaci oku - tutarli deger garantisi
            with self._lock:
                return self._frame_lost_count
        except Exception as e:
            print(f"[HATA - MissionController.frame_lost_count] {e}")
            traceback.print_exc()
            return 0

    # ── Kopru Modu (Bridge Mode) API ─────────────────────────────────────────
    # Kopru modu, dis bir sistemin (GCS, yapay zeka sunucusu, vb.)
    # drone'u dogrudan kontrol etmesine izin verir.
    # Bu modda yerel otonom davranislar (PID, failsafe) devre disi kalabilir.

    def enter_bridge_mode(self) -> None:
        """
        Kopru modunu aktiflestirir.

        Bu mod aktifken, dis bir sistem drone'u dogrudan kontrol eder.
        Yerel otonom davranislar (ornegin PID ile hedef merkezleme)
        devre disi birakilabilir. Mod gecisi loglarda kaydedilir.
        """
        try:
            # Kilit altinda kopru modu bayragini aktif yap
            with self._lock:
                self._bridge_mode = True

            # Mod degisikligini logla - operatorun bilmesi gerekir
            print("[Mission] Kopru modu AKTIF - dis sistem kontrolu baslatildi.")

        except Exception as e:
            print(f"[HATA - MissionController.enter_bridge_mode] {e}")
            traceback.print_exc()

    def search_bridge(self, exit_x: float, entrance_x: float, scan_y: float = 15.0) -> None:
        """
        Kopru alti arama otonomisi:
        1. Kopru cikisina git (exit_x).
        2. Belli bir sure bekle (hedef cikmadiysa).
        3. Kopru girisine don (entrance_x).
        4. 1 metre daha yuksel.
        """
        if self._home_lat is None or self._home_lon is None:
            print("[Mission] Ev noktasi yok, kopru aramasi yapilamiyor.")
            return

        def offset_point(base_lat, base_lon, fwd_m, lat_m, heading_deg=0):
            import math
            R = 6371000.0
            heading_r = math.radians(heading_deg)
            dx = math.sin(heading_r) * fwd_m + math.cos(heading_r) * lat_m
            dy = math.cos(heading_r) * fwd_m - math.sin(heading_r) * lat_m
            dlat = (dy / R) * (180.0 / math.pi)
            dlon = (dx / (R * math.cos(math.radians(base_lat)))) * (180.0 / math.pi)
            return base_lat + dlat, base_lon + dlon

        now = time.time()
        
        # Sadece Guided modda calisir
        self.set_guided_mode()
        
        # Baslangic (Hedef kayboldugu an tetiklenir)
        if self._bridge_search_state == 0:
            print(f"[Mission] KOPRU ARAMA: Cikisa ({exit_x}m) gidiliyor...")
            lat, lon = offset_point(self._home_lat, self._home_lon, exit_x, scan_y)
            self.go_to_global_position(lat, lon, self._target_alt)
            self._bridge_search_state = 1
            self._bridge_timer = now
            
        # Cikisa gitti, biraz bekledi ama bulamadi -> Girise don
        elif self._bridge_search_state == 1 and (now - self._bridge_timer > 10.0):
            print(f"[Mission] KOPRU ARAMA: Cikista bulunamadi. Girise ({entrance_x}m) donuluyor...")
            lat, lon = offset_point(self._home_lat, self._home_lon, entrance_x, scan_y)
            self.go_to_global_position(lat, lon, self._target_alt)
            self._bridge_search_state = 2
            self._bridge_timer = now
            
        # Girise dondu, hala yok -> 1m yuksel
        elif self._bridge_search_state == 2 and (now - self._bridge_timer > 10.0):
            print(f"[Mission] KOPRU ARAMA: Giriste de yok. 1 Metre yukseliniyor...")
            self._target_alt += 1.0
            lat, lon = offset_point(self._home_lat, self._home_lon, entrance_x, scan_y)
            self.go_to_global_position(lat, lon, self._target_alt)
            self._bridge_search_state = 3
            self._bridge_timer = now

    def reset_bridge_search(self):
        """Hedef tekrar bulundugunda arama state'ini sifirlar."""
        if self._bridge_search_state > 0:
            print("[Mission] Hedef bulundu! Kopru aramasi iptal edildi.")
            self._bridge_search_state = 0

    def exit_bridge_mode(self) -> None:
        """
        Kopru modunu deaktiflestirir.

        Dis sistem kontrolu sona erer, yerel otonom davranislar tekrar aktif olur.
        Mod gecisi loglarda kaydedilir.
        """
        try:
            # Kilit altinda kopru modu bayragini pasif yap
            with self._lock:
                self._bridge_mode = False

            # Mod degisikligini logla - yerel kontrol tekrar aktif
            print("[Mission] Kopru modu PASIF - yerel kontrol tekrar aktif.")

        except Exception as e:
            print(f"[HATA - MissionController.exit_bridge_mode] {e}")
            traceback.print_exc()

    @property
    def is_bridge_mode(self) -> bool:
        """
        Kopru modunun aktif olup olmadigini dondurur.

        Thread-safe: self._lock kullanilarak bayrak okunur.

        Returns:
            bool: True = kopru modu aktif, False = normal mod
        """
        try:
            # Kilit altinda kopru modu bayragini oku
            with self._lock:
                return self._bridge_mode
        except Exception as e:
            print(f"[HATA - MissionController.is_bridge_mode] {e}")
            traceback.print_exc()
            return False

    # ── GPS Ev Noktasi (Home Position) API ────────────────────────────────────

    def set_home_position(self, lat: float, lon: float) -> None:
        """
        GPS ev noktasini manuel olarak ayarlar.

        Bu noktaya gore geofence mesafesi hesaplanir.
        Normalde ilk gecerli GPS otomatik olarak kaydedilir,
        ancak bu metod ile manuel olarak da ayarlanabilir.

        Args:
            lat: Ev noktasi enlemi (derece, WGS84)
            lon: Ev noktasi boylami (derece, WGS84)
        """
        try:
            # Kilit altinda ev noktasini kaydet
            with self._lock:
                self._home_lat = lat
                self._home_lon = lon

            # Ev noktasi ayarlandigini logla
            print(f"[Mission] Ev noktasi ayarlandi: lat={lat:.7f}, lon={lon:.7f}")

        except Exception as e:
            print(f"[HATA - MissionController.set_home_position] {e}")
            traceback.print_exc()

    def set_geofence(self, width_m: float, height_m: float) -> None:
        """
        Kalkış noktasını (Köşe) baz alarak uçuş alanının sınırlarını hesaplar.
        
        Args:
            width_m: Dogu-Bati yonundeki uzunluk (metre)
            height_m: Kuzey-Guney yonundeki uzunluk (metre)
        """
        try:
            with self._lock:
                if self._home_lat is None or self._home_lon is None:
                    print("[Mission] Geofence KURULAMADI: Ev noktasi (GPS) henuz alinmadi.")
                    return
                
                # 1 Derece enlem yaklasik 111320 metredir
                lat_deg_per_m = 1.0 / 111320.0
                # Boylam icin cos(enlem) ile carpilir
                lon_deg_per_m = 1.0 / (111320.0 * math.cos(math.radians(self._home_lat)))
                
                # Baslangic noktasini Guney-Bati (SW) kosesi kabul ediyoruz
                self._fence_lat_min = self._home_lat
                self._fence_lat_max = self._home_lat + (height_m * lat_deg_per_m)
                
                self._fence_lon_min = self._home_lon
                self._fence_lon_max = self._home_lon + (width_m * lon_deg_per_m)
                
                self._fence_active = True
                
            print(f"[Mission] GEOFENCE AKTIF: {width_m}x{height_m} metre alan sinirlandirildi.")
        except Exception as e:
            print(f"[HATA - MissionController.set_geofence] {e}")
            traceback.print_exc()

    # ── Ucus Komutlari ────────────────────────────────────────────────────────

    def set_guided_mode(self) -> bool:
        """
        Pixhawk'i hiz komutlarini kabul eden GUIDED moda alir.

        GUIDED mod, velocity ve position komutlarinin islenebilmesi icin
        gerekli olan ucus modudur. Mod degisikligi MAVLink uzerinden yapilir.

        Returns:
            bool: True = mod degisikligi komutu gonderildi, False = hata
        """
        try:
            # GUIDED mod komutunu gonder
            return self._set_mode("GUIDED")
        except Exception as e:
            print(f"[HATA - MissionController.set_guided_mode] {e}")
            traceback.print_exc()
            return False

    def arm(self) -> bool:
        """
        Drone'u arm eder; ilk testlerde otomatik kullanilmamali.

        ARM komutu motorlari calistirmaya hazir hale getirir.
        Gercek ucusta dikkatli kullanilmalidir - sadece guvenli ortamda test edilmeli.

        Returns:
            bool: True = ARM komutu gonderildi, False = hata veya baglanti yok
        """
        try:
            # Baglanti yoksa islem yapma
            if not self._conn:
                return False

            # ArduPilot ARM komutunu gonder
            self._conn.arducopter_arm()
            print("[Mission] ARM komutu gonderildi.")
            return True

        except Exception as e:
            # ARM hatalarini logla - genellikle pre-arm check basarisiz
            print(f"[HATA - MissionController.arm] {e}")
            traceback.print_exc()
            return False

    def set_velocity(
        self,
        vx: float,
        vy: float,
        vz: float = 0.0,
        yaw_rate: float = 0.0,
        min_interval: float = 0.0,
    ) -> None:
        """
        GUIDED modda hedefi merkezde tutacak hiz komutunu Pixhawk'a gonderir.

        NED (North-East-Down) koordinat sisteminde hiz vektorunu Pixhawk'a
        iletir. PID kontrolcu ciktisi bu fonksiyon uzerinden uygulanir.
        min_interval ile komut gonderme sikligi sinirlanabilir.

        Args:
            vx: Kuzey hizi (m/s) - pozitif = kuzey
            vy: Dogu hizi (m/s)  - pozitif = dogu
            vz: Asagi hizi (m/s) - pozitif = asagi (NED)
            yaw_rate: Yaw hizi (rad/s)
            min_interval: Minimum komut arasi (saniye, 0 = sinirsiz)
        """
        try:
            # Baglanti yoksa velocity komutu gonderilemez
            if not self._conn:
                return

            # Telemetri verilerini thread-safe al
            telem = self.get_telemetry()

            # Pixhawk'a bagli degilsek komut gonderme
            if not telem.get("connected"):
                return

            # Minimum aralik kontrolu - cok sik komut gondermemek icin
            now = time.perf_counter()
            if min_interval > 0.0 and (now - self._last_vel_cmd) < min_interval:
                return  # Henuz yeterli sure gecmedi, komutu atla

            # --- GEOFENCE KONTROLU (Alan Disina Cikmayi Engelle) ---
            if self._fence_active:
                current_lat = telem.get("lat", 0.0)
                current_lon = telem.get("lon", 0.0)
                
                # vx: Kuzey(+), Guney(-)
                if vx > 0 and current_lat >= self._fence_lat_max:
                    vx = 0.0
                    # print("[GEOFENCE] Kuzey sinirina ulasildi!")
                elif vx < 0 and current_lat <= self._fence_lat_min:
                    vx = 0.0
                    # print("[GEOFENCE] Guney sinirina ulasildi!")
                    
                # vy: Dogu(+), Bati(-)
                if vy > 0 and current_lon >= self._fence_lon_max:
                    vy = 0.0
                    # print("[GEOFENCE] Dogu sinirina ulasildi!")
                elif vy < 0 and current_lon <= self._fence_lon_min:
                    vy = 0.0
                    # print("[GEOFENCE] Bati sinirina ulasildi!")

            # Hiz komutu referans cercevesini belirle (BODY veya LOCAL)
            frame = self._mav_frame()

            # MAVLink SET_POSITION_TARGET_LOCAL_NED mesajini gonder
            # type_mask = 0x05C7: Sadece velocity ve yaw_rate aktif
            # position, acceleration ve yaw ignore edilir
            self._conn.mav.set_position_target_local_ned_send(
                0,                               # time_boot_ms (kullanilmiyor)
                self._conn.target_system,        # Hedef sistem ID
                self._conn.target_component,     # Hedef bilesen ID
                frame,                           # Referans cercevesi
                # Bitmask: Sadece velocity + yaw_rate aktif
                # position, acceleration ve yaw ignore edilir; vx/vy/vz kullanilir
                0x05C7,
                0, 0, 0,          # x, y, z pozisyon (kullanilmiyor)
                vx, vy, vz,       # velocity - hedefi merkezlemek icin
                0, 0, 0,          # ivme (kullanilmiyor)
                0, yaw_rate,      # yaw (kullanilmiyor), yaw_rate
            )

            # Son velocity komutu zamanini guncelle - timeout kontrolu icin
            self._last_vel_cmd = now

        except Exception as e:
            # Velocity komut hatalarini logla
            print(f"[HATA - MissionController.set_velocity] {e}")
            traceback.print_exc()

    def hover(self) -> None:
        """
        Hedef kaybi veya manuel komutta drone'u oldugu yerde durdurur.

        Sifir hiz komutu 3 kez ardindan gonderilir. Tekrar gondermek
        Pixhawk'in komutu aldiginden emin olmak icindir (paket kaybi onlemi).
        Her komut arasi 50ms beklenir.
        """
        try:
            # 3 kez sifir hiz komutu gonder - paket kaybi olasiligi azaltilir
            for _ in range(3):
                self.set_velocity(0.0, 0.0, 0.0)
                time.sleep(0.05)  # 50ms aralik - Pixhawk'in isleme suresi
        except Exception as e:
            print(f"[HATA - MissionController.hover] {e}")
            traceback.print_exc()

    def avoid_obstacle(self, direction: str, speed_xy: float, speed_z: float) -> None:
        """
        Engel tespit edildiginde drone'a kacinma manevrasi yaptirir.
        
        Args:
            direction: "LEFT", "RIGHT" veya "UP"
            speed_xy: Yatay kacinma hizi (m/s)
            speed_z: Dikey tırmanis hizi (m/s, NED formatinda negatif olmali)
        """
        try:
            print(f"[Mission] AVOID MANEUVER: {direction}")
            
            vx = 0.0
            vy = 0.0
            vz = 0.0
            
            if direction == "LEFT":
                vy = -speed_xy  # Sola git (NED'de vy negatif)
            elif direction == "RIGHT":
                vy = speed_xy   # Saga git
            elif direction == "UP":
                vz = speed_z    # Yukari cik (NED'de vz negatif)
                
            # Hiz komutunu gönder
            self.set_velocity(vx, vy, vz)
            
            # Durumu AVOIDING yap
            self.set_state(MissionState.AVOIDING)
            
        except Exception as e:
            print(f"[HATA - MissionController.avoid_obstacle] {e}")
            traceback.print_exc()

    def land(self) -> None:
        """
        Gorev tamamlaninca veya cikista guvenli LAND modunu baslatir.

        LAND modu Pixhawk'in kendi inis algoritmasini kullanir.
        GPS ve barometrik irtifa kullanarak guvenli inis yapar.
        Durumu LANDING'e cevirir.
        """
        try:
            print("[Mission] LAND komutu gonderiliyor...")

            # Pixhawk'i LAND moduna al
            self._set_mode("LAND")

            # Gorev durumunu LANDING olarak guncelle
            self.set_state(MissionState.LANDING)

        except Exception as e:
            print(f"[HATA - MissionController.land] {e}")
            traceback.print_exc()

    def go_to_global_position(self, target_lat: float, target_lon: float, target_alt: float) -> None:
        """
        Drone'u otonom olarak (GUIDED modda) belirli bir GPS koordinatina ucurur.
        """
        try:
            if not self._conn:
                return

            # GUIDED moda gecisi garantile
            if self.get_telemetry().get("mode") != "GUIDED":
                self._set_mode("GUIDED")
                
            self.set_state(MissionState.NAVIGATING)
            
            # MAVLink SET_POSITION_TARGET_GLOBAL_INT mesaji gonder
            # alt degeri milimetre degil metre olarak gonderilir, MAV_FRAME_GLOBAL_RELATIVE_ALT
            self._conn.mav.set_position_target_global_int_send(
                0,                                  # time_boot_ms
                self._conn.target_system,           # target_system
                self._conn.target_component,        # target_component
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT, # referans: kalkis noktasina gore irtifa
                0x0DF8,                             # type_mask: sadece pozisyon aktif (vx, vy, vz vs yoksay)
                int(target_lat * 1e7),              # lat_int
                int(target_lon * 1e7),              # lon_int
                target_alt,                         # alt
                0, 0, 0,                            # vx, vy, vz
                0, 0, 0,                            # afx, afy, afz
                0, 0                                # yaw, yaw_rate
            )
            print(f"[Mission] Navigasyon baslatildi: Hedef lat={target_lat:.6f}, lon={target_lon:.6f}")
        except Exception as e:
            print(f"[HATA - MissionController.go_to_global_position] {e}")
            traceback.print_exc()

    def get_distance_to_location(self, target_lat: float, target_lon: float) -> float:
        """Mevcut konum ile hedef konum arasindaki yatay mesafeyi (metre) dondurur."""
        try:
            telem = self.get_telemetry()
            curr_lat = telem.get("lat")
            curr_lon = telem.get("lon")
            if curr_lat is None or curr_lon is None or curr_lat == 0.0:
                return 99999.0
                
            return self._haversine_distance(curr_lat, curr_lon, target_lat, target_lon)
        except Exception as e:
            print(f"[HATA - MissionController.get_distance_to_location] {e}")
            return 99999.0

    def emergency(self, reason: str = "Acil durum") -> None:
        """
        Acil durumda LAND moduna gecip sebebi kaydeder.

        Tekrar cagrilirsa yoksay (zaten acil durumdaysa).
        Bu metod sadece bir kez calisir - birden fazla acil durum
        tetikleyicisi ayni anda cagirsa sadece ilki islenir.

        Args:
            reason: Acil durum sebebi (log ve UI icin)
        """
        try:
            # Kilit altinda acil durum kontrolu yap
            with self._lock:
                # Zaten acil durumdaysak tekrar tetikleme
                if self.state == MissionState.EMERGENCY:
                    return
                # Acil durum sebebini kaydet
                self._emergency_reason = reason

            # Acil durumu konsola logla - dikkat cekici format
            print(f"[Mission] *** ACIL DURUM: {reason} ***")

            # Pixhawk'i LAND moduna al - en guvenli eylem
            self._set_mode("LAND")

            # Durumu EMERGENCY'e cevir
            self.set_state(MissionState.EMERGENCY)

        except Exception as e:
            print(f"[HATA - MissionController.emergency] {e}")
            traceback.print_exc()
            # Acil durum fonksiyonunda hata olursa yine de LAND dene
            try:
                self._set_mode("LAND")
            except Exception as e2:
                print(f"[HATA - MissionController.emergency - yedek LAND] {e2}")
                traceback.print_exc()

    # ── Guvenlik Kontrolleri ──────────────────────────────────────────────────

    def check_safety(self) -> bool:
        """
        Her frame'de ucus guvenligini kontrol eder; risk varsa LAND tetikler.

        Kontrol sirasi (oncelik sirasina gore):
          1. MAVLink baglanti kontrolu
          2. Heartbeat zaman asimi
          3. Dusuk batarya
          4. Maksimum irtifa asimi
          5. Minimum irtifa kontrolu
          6. GPS geofence kontrolu (ev noktasindan uzaklik)
          7. Velocity timeout korumasi (CENTERING durumunda)
          8. Kademeli frame kaybi failsafe (hover -> arama -> RTL/LAND)

        Returns:
            True = guvenli, False = acil durum tetiklendi
        """
        try:
            # Telemetri verilerini thread-safe al
            telem = self.get_telemetry()

            # ── 1. Baglanti Kontrolu ─────────────────────────────────────────────
            # MAVLink baglantisi kesilmisse acil durum tetikle
            if not telem.get("connected"):
                self.emergency("MAVLink baglantisi kesildi")
                return False

            # ── 2. Heartbeat Zaman Asimi ─────────────────────────────────────────
            # Pixhawk'tan belirli sure heartbeat gelmezse acil durum
            try:
                elapsed = time.perf_counter() - telem["last_heartbeat"]
                if elapsed > self.HEARTBEAT_TIMEOUT and telem["last_heartbeat"] > 0:
                    self.emergency(f"Heartbeat zaman asimi ({elapsed:.1f}s)")
                    return False
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - heartbeat] {e}")
                traceback.print_exc()

            # ── 3. Dusuk Batarya Kontrolu ────────────────────────────────────────
            # Batarya seviyesi esik altina dustuyse acil inis
            try:
                if telem.get("battery_pct", 100.0) < self.LOW_BATTERY_PCT:
                    self.emergency(f"Dusuk batarya (%{telem['battery_pct']:.0f})")
                    return False
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - batarya] {e}")
                traceback.print_exc()

            # ── 4. Maksimum Irtifa Kontrolu ──────────────────────────────────────
            # Izin verilen maksimum irtifanin uzerine ciktiysa acil durum
            try:
                if telem.get("alt_rel", 0.0) > self.MAX_ALT_M:
                    self.emergency(f"Maksimum irtifa asildi ({telem['alt_rel']:.1f}m)")
                    return False
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - maks_irtifa] {e}")
                traceback.print_exc()

            # ── 5. Minimum Irtifa Kontrolu ───────────────────────────────────────
            # Cok alcakta ucuyorsa ve arm durumundaysa guvenli inis baslat
            try:
                if telem.get("alt_rel", 0.0) < self.MIN_ALT_M and telem.get("armed", False):
                    with self._lock:
                        state = self.state
                    # LANDING veya EMERGENCY durumundaysa tekrar inis komutu verme
                    if state not in (MissionState.LANDING, MissionState.EMERGENCY):
                        self.land()
                        return False
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - min_irtifa] {e}")
                traceback.print_exc()

            # ── 6. GPS Geofence Kontrolu ─────────────────────────────────────────
            # Ev noktasi ayarlanmissa, mesafe kontrolu yap
            # Drone izin verilen yaricapin disina ciktiysa acil durum tetikle
            try:
                with self._lock:
                    home_lat = self._home_lat
                    home_lon = self._home_lon

                if home_lat is not None and home_lon is not None:
                    # Mevcut konum ile ev noktasi arasindaki mesafeyi hesapla
                    dist = self._haversine_distance(
                        home_lat, home_lon,
                        telem.get("lat", 0.0), telem.get("lon", 0.0),
                    )
                    # Geofence yaricapi asildi mi kontrol et
                    if dist > self.GEOFENCE_RADIUS_M:
                        self.emergency(
                            f"GPS geofence asildi! Mesafe: {dist:.1f}m "
                            f"(limit: {self.GEOFENCE_RADIUS_M:.0f}m)"
                        )
                        return False
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - geofence] {e}")
                traceback.print_exc()

            # ── 7. Velocity Timeout Korumasi ─────────────────────────────────────
            # CENTERING durumundayken belirli sure velocity komutu gelmezse
            # otomatik hover yap - PID veya tracker cokmus olabilir
            try:
                with self._lock:
                    current_state = self.state
                    last_vel = self._last_vel_cmd

                if current_state == MissionState.CENTERING and last_vel > 0.0:
                    # Son velocity komutundan bu yana gecen sure
                    vel_elapsed = time.perf_counter() - last_vel
                    if vel_elapsed > self.VELOCITY_TIMEOUT:
                        # Velocity komutu zaman asimina ugradi - otomatik hover
                        print(
                            f"[Mission] Velocity timeout ({vel_elapsed:.2f}s) "
                            f"- otomatik hover baslatiliyor."
                        )
                        self.hover()
                        # Durumu TRACKING'e dusur - yeni komut bekle
                        self.set_state(MissionState.TRACKING)
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - vel_timeout] {e}")
                traceback.print_exc()

            # ── 8. Kademeli Frame Kaybi Failsafe ─────────────────────────────────
            # Frame kaybi arttikca asamali tepki verilir:
            #   Seviye 1 (MAX_FRAME_LOST):      Hover - yerinde dur, hedefi bekle
            #   Seviye 2 (MAX_FRAME_LOST * 2):  Arama deseni - hedefi bulmaya calis
            #   Seviye 3 (MAX_FRAME_LOST * 3):  RTL veya LAND - gorevi sonlandir
            try:
                with self._lock:
                    lost_count = self._frame_lost_count
                    current_state_for_frame = self.state

                if lost_count >= self.MAX_FRAME_LOST:
                    if current_state_for_frame in (MissionState.CENTERING, MissionState.TRACKING):
                        if lost_count >= self.MAX_FRAME_LOST * 3:
                            # ── Seviye 3: RTL veya LAND ──────────────────────────────
                            # Uzun suredir hedef gorulenemiyor, gorevi sonlandir
                            # RTL denenecek, basarisiz olursa LAND kullanilacak
                            print(
                                f"[Mission] Frame kaybi seviye 3 "
                                f"({lost_count} frame) - RTL/LAND baslatiliyor."
                            )
                            # Once RTL dene (ev noktasina donus)
                            rtl_ok = self._set_mode("RTL")
                            if not rtl_ok:
                                # RTL basarisizsa guvenli inis yap
                                print("[Mission] RTL basarisiz, LAND moduna geciliyor.")
                                self._set_mode("LAND")
                            # Durumu LANDING'e cevir
                            self.set_state(MissionState.LANDING)

                        elif lost_count >= self.MAX_FRAME_LOST * 2:
                            # ── Seviye 2: Arama Deseni ───────────────────────────────
                            # Hedef belirli suredir gorulenemiyor, arama baslat
                            # Arama deseni ust katman tarafindan uygulanabilir
                            print(
                                f"[Mission] Frame kaybi seviye 2 "
                                f"({lost_count} frame) - arama deseni baslatiliyor."
                            )
                            # Hover durumunda kal ama arama deseni baslat sinyali ver
                            # Not: Gercek arama deseni ust katmanda uygulanir
                            self.hover()
                            self.set_state(MissionState.TRACKING)

                        else:
                            # ── Seviye 1: Hover ──────────────────────────────────────
                            # Hedef kayboldu ama henuz kisa sure gecti
                            # Yerinde dur ve hedefin tekrar gorunmesini bekle
                            print(
                                f"[Mission] Frame kaybi seviye 1 "
                                f"({lost_count} frame) - hover moduna geciliyor."
                            )
                            self.hover()
                            self.set_state(MissionState.TRACKING)
            except Exception as e:
                print(f"[HATA - MissionController.check_safety - frame_kaybi] {e}")
                traceback.print_exc()

            # Tum kontroller gecti - ucus guvenli
            return True

        except Exception as e:
            print(f"[HATA - MissionController.check_safety] {e}")
            traceback.print_exc()
            # Guvenlik kontrolunde genel hata - guvenli tarafta kal
            return False

    # ── Telemetri Thread ──────────────────────────────────────────────────────

    def _telemetry_loop(self) -> None:
        """
        Pixhawk mesajlarini surekli okuyup telemetri alanlarini gunceller.

        Bu metod ayri bir thread icerisinde calisir ve _running True oldugu
        surece donguye devam eder. Baglanti koparsa otomatik yeniden baglanir.
        Ilk gecerli GPS konumu otomatik olarak ev noktasi kaydedilir.
        """
        # Ana dongu - baglanti koparsa yeniden baglanmayi dener
        while self._running:
            try:
                # ── Pixhawk'a Baglan ─────────────────────────────────────────
                print(f"[Mission] Baglaniyor: {self.port}")

                # MAVLink seri port baglantisi olustur
                self._conn = mavutil.mavlink_connection(self.port, baud=self.baud)

                # Ilk heartbeat'i bekle - Pixhawk'in hazir oldugunu dogrular
                print("[Mission] Heartbeat bekleniyor...")
                self._conn.wait_heartbeat(timeout=15)
                print(f"[Mission] Baglandi. sistem={self._conn.target_system}")

                # Baglanti durumunu guncelle
                with self._lock:
                    self._telem["connected"] = True
                    self._telem["last_heartbeat"] = time.perf_counter()

                # ── Veri Stream Istegi ────────────────────────────────────────
                # Pixhawk'tan duzenli telemetri verisi akmasi icin istek gonder
                # MAV_DATA_STREAM_ALL: Tum veri tiplerini iste
                # 10 Hz: Saniyede 10 mesaj, 1 = aktif
                try:
                    self._conn.mav.request_data_stream_send(
                        self._conn.target_system,
                        self._conn.target_component,
                        mavutil.mavlink.MAV_DATA_STREAM_ALL,
                        10, 1,  # 10 Hz hizinda, aktif
                    )
                except Exception as e:
                    print(f"[HATA - MissionController._telemetry_loop - data_stream] {e}")
                    traceback.print_exc()

                # ── Mesaj Okuma Dongusu ───────────────────────────────────────
                # Surekli Pixhawk mesajlarini oku ve isle
                while self._running:
                    try:
                        # Belirtilen mesaj tiplerini filtrele ve oku
                        msg = self._conn.recv_match(
                            type=[
                                "GLOBAL_POSITION_INT",   # GPS konumu
                                "ATTITUDE",              # Aci bilgileri (roll, pitch)
                                "VFR_HUD",               # Yer hizi
                                "HEARTBEAT",             # Kalp atisi - baglanti kontrolu
                                "BATTERY_STATUS",        # Batarya durumu
                                "SYS_STATUS",            # Sistem durumu
                            ],
                            blocking=True,    # Mesaj gelene kadar bekle
                            timeout=1.0,      # Maksimum 1 saniye bekle
                        )

                        # Zaman asimi - mesaj gelmedi, donguye devam et
                        if msg is None:
                            continue

                        # Gelen mesaji isle ve telemetri verilerini guncelle
                        self._parse_message(msg)

                        # ── Otomatik Ev Noktasi Kaydi ────────────────────────────
                        # Ilk gecerli GPS konumunu ev noktasi olarak kaydet
                        # Sadece bir kez yapilir - _home_lat None ise
                        try:
                            if msg.get_type() == "GLOBAL_POSITION_INT":
                                with self._lock:
                                    home_set = self._home_lat is not None
                                if not home_set:
                                    # GPS koordinatlarini oku (1e7 ile bolunmus format)
                                    first_lat = msg.lat / 1e7
                                    first_lon = msg.lon / 1e7
                                    # Gecerli GPS kontrolu - (0,0) noktasi gecersiz
                                    if abs(first_lat) > 0.001 and abs(first_lon) > 0.001:
                                        self.set_home_position(first_lat, first_lon)
                                        print(
                                            f"[Mission] Otomatik ev noktasi kaydedildi: "
                                            f"lat={first_lat:.7f}, lon={first_lon:.7f}"
                                        )
                        except Exception as e:
                            print(f"[HATA - MissionController._telemetry_loop - ev_noktasi] {e}")
                            traceback.print_exc()

                    except Exception as e:
                        # Mesaj okuma hatasi - dongude devam et, thread cokmesin
                        print(f"[HATA - MissionController._telemetry_loop - mesaj_oku] {e}")
                        traceback.print_exc()
                        time.sleep(0.1)  # Sik hata durumunda CPU korumasi

            except Exception as e:
                # ── Baglanti Hatasi Yonetimi ──────────────────────────────────
                # Hata durumunda baglanti kopuk olarak isaretle
                # 3 saniye bekle ve yeniden baglanmayi dene
                print(f"[HATA - MissionController._telemetry_loop] Telemetri hatasi: {e}")
                traceback.print_exc()
                with self._lock:
                    self._telem["connected"] = False
                time.sleep(3.0)  # Yeniden baglanti denemesi oncesi bekleme

    def _parse_message(self, msg) -> None:
        """
        MAVLink mesajlarini irtifa, batarya, mod ve durum bilgisine cevirir.

        Gelen MAVLink mesajinin tipine gore ilgili telemetri alanlarini gunceller.
        Tum guncellemeler self._lock altinda yapilir (thread-safe).

        Desteklenen mesaj tipleri:
          - GLOBAL_POSITION_INT: GPS konumu, irtifa, bas acisi
          - ATTITUDE: Roll ve pitch acilari
          - VFR_HUD: Yer hizi
          - HEARTBEAT: Baglanti durumu, arm durumu, ucus modu
          - BATTERY_STATUS: Batarya doluluk orani
          - SYS_STATUS: Sistem batarya durumu (yedek kaynak)

        Args:
            msg: pymavlink MAVLink mesaj nesnesi
        """
        try:
            # Mesaj tipini al
            mtype = msg.get_type()

            # Kilit altinda telemetri verilerini guncelle
            with self._lock:
                if mtype == "GLOBAL_POSITION_INT":
                    # ── GPS Konum Verisi ─────────────────────────────────────────
                    # lat/lon: 1e7 carpani ile gonderilir (integer format)
                    # alt: milimetre cinsinden gonderilir
                    # relative_alt: kalkis noktasina goreceli irtifa (mm)
                    # hdg: bas acisi, 100 ile carpilmis (centidegree)
                    try:
                        self._telem["lat"]     = msg.lat / 1e7
                        self._telem["lon"]     = msg.lon / 1e7
                        self._telem["alt_msl"] = msg.alt / 1000.0
                        self._telem["alt_rel"] = msg.relative_alt / 1000.0
                        self._telem["heading"] = msg.hdg / 100.0
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - GPS] {e}")
                        traceback.print_exc()

                elif mtype == "ATTITUDE":
                    # ── Aci Bilgileri ─────────────────────────────────────────────
                    # Roll ve pitch radyandan dereceye cevrilir
                    # Drone'un egim durumunu gosterir
                    try:
                        self._telem["roll"]  = math.degrees(msg.roll)
                        self._telem["pitch"] = math.degrees(msg.pitch)
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - ATTITUDE] {e}")
                        traceback.print_exc()

                elif mtype == "VFR_HUD":
                    # ── Yer Hizi ─────────────────────────────────────────────────
                    # Groundspeed: GPS'ten hesaplanan yer hizi (m/s)
                    try:
                        self._telem["groundspeed"] = msg.groundspeed
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - VFR_HUD] {e}")
                        traceback.print_exc()

                elif mtype == "HEARTBEAT":
                    # ── Kalp Atisi / Baglanti Kontrolu ───────────────────────────
                    # Son heartbeat zamanini guncelle - timeout kontrolu icin
                    try:
                        self._telem["last_heartbeat"] = time.perf_counter()

                        # Arm durumunu kontrol et - bitmask ile
                        # MAV_MODE_FLAG_SAFETY_ARMED biti 1 ise motorlar arm durumunda
                        self._telem["armed"] = bool(
                            msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                        )

                        # Ucus modunu kaydet (custom_mode: ArduPilot mod numarasi)
                        if hasattr(msg, "custom_mode"):
                            self._telem["mode"] = str(msg.custom_mode)
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - HEARTBEAT] {e}")
                        traceback.print_exc()

                elif mtype == "BATTERY_STATUS":
                    # ── Batarya Durumu ────────────────────────────────────────────
                    # battery_remaining: kalan kapasite yuzde olarak (0-100)
                    # -1 degeri gecersiz veriyi gosterir
                    try:
                        if msg.battery_remaining >= 0:
                            self._telem["battery_pct"] = float(msg.battery_remaining)
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - BATTERY] {e}")
                        traceback.print_exc()

                elif mtype == "SYS_STATUS":
                    # ── Sistem Durumu (Yedek Batarya Kaynagi) ────────────────────
                    # BATTERY_STATUS gelmezse SYS_STATUS'dan batarya okunur
                    try:
                        if msg.battery_remaining >= 0:
                            self._telem["battery_pct"] = float(msg.battery_remaining)
                    except Exception as e:
                        print(f"[HATA - MissionController._parse_message - SYS_STATUS] {e}")
                        traceback.print_exc()

        except Exception as e:
            print(f"[HATA - MissionController._parse_message] {e}")
            traceback.print_exc()

    # ── Dahili Yardimci Metodlar ──────────────────────────────────────────────

    def _set_mode(self, mode_name: str) -> bool:
        """
        Pixhawk ucus modunu GUIDED, LAND gibi modlara degistirir.

        MAVLink SET_MODE mesaji gondererek Pixhawk'in ucus modunu degistirir.
        Mod isimleri ArduPilot'un mode_mapping tablosundan alinir.

        Args:
            mode_name: Hedef ucus modu ismi (ornek: "GUIDED", "LAND", "RTL")

        Returns:
            bool: True = mod komutu gonderildi, False = hata
        """
        try:
            # Baglanti yoksa mod degistirilemiyor
            if not self._conn:
                return False

            # ArduPilot mod isimlerini numara karsiligina ceviren tablodan oku
            mode_id = self._conn.mode_mapping().get(mode_name)

            # Bilinmeyen mod ismi kontrolu
            if mode_id is None:
                print(f"[Mission] Bilinmeyen mod: {mode_name}")
                return False

            # MAVLink SET_MODE mesajini gonder
            # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED: ArduPilot custom mod kullan
            self._conn.mav.set_mode_send(
                self._conn.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id,
            )

            # Mod degisikligini logla
            print(f"[Mission] Mod komutu: {mode_name}")
            return True

        except Exception as e:
            # Mod degisikligi hatasini logla
            print(f"[HATA - MissionController._set_mode] {e}")
            traceback.print_exc()
            return False

    def _mav_frame(self) -> int:
        """
        Velocity komutunun govdeye mi dunyaya mi gore yorumlanacagini secer.

        Referans cercevesi secenekleri:
          - LOCAL_NED: Kuzey-Dogu-Asagi (dunya koordinatlari)
          - BODY_NED: Govde koordinatlari (drone'un yonune gore)
          - BODY_OFFSET_NED: Govde offset (varsayilan, en kullanisli)

        Returns:
            int: MAVLink frame enum degeri
        """
        try:
            # Konfigurasyondaki frame ismini buyuk harfe cevir
            frame_name = str(self.velocity_frame).upper()

            # Frame ismine gore uygun MAVLink enum degerini don
            if frame_name == "LOCAL_NED":
                return mavutil.mavlink.MAV_FRAME_LOCAL_NED
            if frame_name == "BODY_NED":
                return mavutil.mavlink.MAV_FRAME_BODY_NED

            # Varsayilan: BODY_OFFSET_NED - en yaygin kullanim
            return mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED

        except Exception as e:
            print(f"[HATA - MissionController._mav_frame] {e}")
            traceback.print_exc()
            # Hata durumunda varsayilan frame don
            return mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED

    @staticmethod
    def _haversine_distance(
        lat1: float, lon1: float,
        lat2: float, lon2: float,
    ) -> float:
        """
        Iki GPS noktasi arasindaki mesafeyi Haversine formuluyle hesaplar.

        Haversine formulu, kure uzerindeki iki nokta arasindaki en kisa
        mesafeyi (buyuk cember mesafesi) hesaplar. Kisa mesafelerde
        yeterli dogruluk saglar (<10km icin ~1m hassasiyet).

        Args:
            lat1: Birinci noktanin enlemi (derece)
            lon1: Birinci noktanin boylami (derece)
            lat2: Ikinci noktanin enlemi (derece)
            lon2: Ikinci noktanin boylami (derece)

        Returns:
            float: Iki nokta arasindaki mesafe (metre)
        """
        try:
            # Dunya yaricapi (metre) - WGS84 ortalama yaricap
            R = 6_371_000.0

            # Dereceleri radyana cevir
            lat1_r = math.radians(lat1)
            lat2_r = math.radians(lat2)
            dlat   = math.radians(lat2 - lat1)  # Enlem farki (radyan)
            dlon   = math.radians(lon2 - lon1)  # Boylam farki (radyan)

            # Haversine formulu
            # a = sin^2(dlat/2) + cos(lat1) * cos(lat2) * sin^2(dlon/2)
            a = (
                math.sin(dlat / 2.0) ** 2
                + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2.0) ** 2
            )

            # c = 2 * atan2(sqrt(a), sqrt(1-a)) - merkez aci
            c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

            # Mesafe = yaricap * merkez aci (metre)
            return R * c

        except Exception as e:
            print(f"[HATA - MissionController._haversine_distance] {e}")
            traceback.print_exc()
            return 0.0
