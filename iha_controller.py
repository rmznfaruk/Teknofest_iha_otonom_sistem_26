"""
iha_controller.py
------------------
Teknofest 2026 - IHA (tasiyici sabit kanat) gorev kontrolcusu.

TAM OTONOM GOREV: Kalkis -> Tek gecis tarama -> (hedef bulunca) birakma
-> Otomatik inis. Mission Planner'a TEK SEFERDE yuklenen mission dosyasi
TAKEOFF + tek dogru hat + LAND komutlarini icerir. Sahada tek yapman
gereken: Pixhawk'i AUTO moda al, arm et - gerisi otomatik yurur.

ArduPilot Plane, MAVLink (pymavlink) uzerinden:
  - Kamera FOV'u (106 derece) 25m irtifada 30m genisligi tek gecişte
    kapsadigi icin lawnmower/zigzag YOK - tek duz hat yeterli
  - Hedef tespit edilince guvenli sartlarda drone birakma (bu adim
    companion computer'in goruntu isleme sonucuna gore OTOMATIK tetiklenir,
    manuel mudahale gerekmez)
  - Birakma sonrasi mission devam edip otomatik LAND'a gider

Sorumluluklar:
  - Tam otonom mission dosyasi (TAKEOFF+WAYPOINT+LAND) uretip Mission
    Planner'a yuklenecek .waypoints dosyasi olarak disari verme
  - Roll/pitch toleransi icindeyken birakma servosunu tetikleme
  - Birakma sonrasi agirlik/CG degisimine karsi kisa stabilizasyon bekleme
  - Ana MissionController (drone) ile ayni telemetri/guvenlik felsefesi

Baglanti: mission_controller.py ile ayni Pixhawk'a (IHA) baglanir,
ama FARKLI bir arac oldugu icin ayri port/baglanti kullanilmalidir.
Drone ayri bir Pixhawk'a sahip oldugu icin iki kontrolcu paralel calisir,
IHA drone'u biraktiktan sonra drone kendi mission_controller.py'sini
kendi baslatir (fiziksel ayrilma tetikleyicisi).
"""

import threading
import time
import math
import traceback
from enum import Enum, auto
from typing import List, Optional, Tuple

try:
    from pymavlink import mavutil
    MAVLINK_OK = True
except ImportError:
    MAVLINK_OK = False
    print("[IHA] UYARI: pymavlink yuklu degil. Simulasyon modunda calisir.")


# ─── Durum Makinesi ───────────────────────────────────────────────────────────

class IhaState(Enum):
    """IHA gorev durum makinesi - tam otonom, tek gecis tarama."""
    IDLE          = auto()   # Beklemede - AUTO mod + arm bekleniyor
    TAKEOFF       = auto()   # Otomatik kalkis (mission item 1: MAV_CMD_NAV_TAKEOFF)
    SCANNING      = auto()   # Tek duz hat boyunca tarama, AUTO mod - lawnmower YOK
    TARGET_FOUND  = auto()   # Hedef tespit edildi, birakma icin sartlar kontrol ediliyor
    RELEASING     = auto()   # Birakma servosu tetiklendi, dogrulama bekleniyor
    POST_RELEASE  = auto()   # Birakma sonrasi kisa stabilizasyon
    RETURN_LAND   = auto()   # Mission'daki LAND item'i otomatik devreye giriyor
    EMERGENCY     = auto()   # Acil durum


# ─── Ana Kontrolcu ────────────────────────────────────────────────────────────

class IhaController:
    """
    ArduPilot Plane (AUTO/GUIDED) uzerinden IHA kontrolu.

    Kullanim:
        iha = IhaController(port="tcp:127.0.0.1:5760")
        iha.start()
        wps = iha.generate_scan_waypoints(origin_lat, origin_lon, heading_deg=0)
        iha.upload_and_start_scan(wps)
        ...
        if hedef_tespit_edildi:
            iha.release_drone()
        iha.return_and_land()
        iha.stop()
    """

    # ── Fiziksel / Gorev Sabitleri (Varsayilanlar) ────────────
    # Bu degerler __init__ icinde config.yaml'dan guncellenir
    TOTAL_WEIGHT_G          = 2740.0   
    WEIGHT_WITHOUT_DRONE_G  = 2600.0   
    DRONE_WEIGHT_G          = 140.0    

    SCAN_ALTITUDE_M         = 25.0     
    SCAN_SPEED_MIN_MS       = 10.0     
    SCAN_SPEED_MAX_MS       = 15.0     
    SCAN_AREA_LENGTH_M      = 100.0    
    SCAN_AREA_WIDTH_M       = 30.0     
    SCAN_LANE_SPACING_M     = 15.0     

    # ── Birakma Mekanizmasi Sabitleri ─────────────────────────────────────────
    RELEASE_SERVO_CHANNEL   = 9        
    RELEASE_PWM_LOCKED      = 1100     
    RELEASE_PWM_OPEN        = 1900     
    RELEASE_MAX_ROLL_DEG    = 8.0      
    RELEASE_MAX_PITCH_DEG   = 8.0      
    RELEASE_MIN_ALT_M       = 20.0     
    RELEASE_MAX_ALT_M       = 35.0     
    POST_RELEASE_STABILIZE_S = 2.0     

    HEARTBEAT_TIMEOUT       = 5.0
    LOW_BATTERY_PCT         = 20.0

    def __init__(
        self,
        port: str = "/dev/ttyUSB1",
        baud: int = 57600,
    ):
        self.port = port
        self.baud = baud

        self._conn = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._pause_telemetry = False

        self.state: IhaState = IhaState.IDLE

        self._telem = {
            "lat": 0.0,
            "lon": 0.0,
            "alt_rel": 0.0,
            "heading": 0.0,
            "groundspeed": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "battery_pct": 100.0,
            "armed": False,
            "mode": "",
            "connected": False,
            "last_heartbeat": 0.0,
        }

        self._released = False
        self._emergency_reason = ""

    # ── Baglanti / Thread Yonetimi ────────────────────────────────────────────

    def start(self) -> bool:
        """Pixhawk'a baglanir ve telemetri thread'ini baslatir."""
        if not MAVLINK_OK:
            print("[IHA] Simulasyon modu - gercek baglanti yok.")
            self._running = True
            return True
        try:
            self._conn = mavutil.mavlink_connection(self.port, baud=self.baud)
            self._conn.wait_heartbeat(timeout=10)
            with self._lock:
                self._telem["connected"] = True
            self._running = True
            self._thread = threading.Thread(target=self._telemetry_loop, daemon=True)
            self._thread.start()
            print("[IHA] Baglanti kuruldu.")
            return True
        except Exception as e:
            print(f"[HATA - IhaController.start] {e}")
            traceback.print_exc()
            return False

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _telemetry_loop(self):
        while self._running:
            if self._pause_telemetry:
                time.sleep(0.1)
                continue
            try:
                msg = self._conn.recv_match(blocking=True, timeout=1.0)
                if msg is None:
                    continue
                self._parse_message(msg)
            except Exception as e:
                print(f"[HATA - IhaController._telemetry_loop] {e}")
                traceback.print_exc()

    def _parse_message(self, msg):
        mtype = msg.get_type()
        with self._lock:
            if mtype == "GLOBAL_POSITION_INT":
                self._telem["lat"] = msg.lat / 1e7
                self._telem["lon"] = msg.lon / 1e7
                self._telem["alt_rel"] = msg.relative_alt / 1000.0
                self._telem["heading"] = msg.hdg / 100.0
            elif mtype == "ATTITUDE":
                self._telem["roll"] = math.degrees(msg.roll)
                self._telem["pitch"] = math.degrees(msg.pitch)
            elif mtype == "VFR_HUD":
                self._telem["groundspeed"] = msg.groundspeed
            elif mtype == "HEARTBEAT":
                self._telem["last_heartbeat"] = time.perf_counter()
                self._telem["armed"] = bool(
                    msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                )
                if hasattr(msg, "custom_mode"):
                    self._telem["mode"] = str(msg.custom_mode)
            elif mtype == "BATTERY_STATUS":
                if msg.battery_remaining >= 0:
                    self._telem["battery_pct"] = float(msg.battery_remaining)

    def get_telemetry(self) -> dict:
        with self._lock:
            return dict(self._telem)

    # ── Tarama Waypoint Uretimi (Lawnmower) ───────────────────────────────────

    def generate_scan_line(
        self,
        origin_lat: float,
        origin_lon: float,
        heading_deg: float = 0.0,
    ) -> List[Tuple[float, float, float]]:
        """
        Kamera FOV'u (106 derece yatay) 25m irtifada 30m genisligi TEK
        GECISTE kapsadigi icin lawnmower/zigzag GEREKMEZ. Bu fonksiyon
        sahanin uzun kenari (100m) boyunca TEK bir duz hat uretir:
        baslangic noktasi (origin) ve bitis noktasi (100m ileride).

        origin, tarama hattinin baslangic noktasi (kalkis sonrasi
        ulasilacak ilk nokta) kabul edilir. heading_deg, hattin yonudur
        (0 = kuzey).

        Returns:
            [(lat, lon, alt), (lat, lon, alt)] - sadece 2 nokta: baslangic ve bitis.
        """
        try:
            heading_r = math.radians(heading_deg)
            dx = math.sin(heading_r) * self.SCAN_AREA_LENGTH_M
            dy = math.cos(heading_r) * self.SCAN_AREA_LENGTH_M

            R = 6_371_000.0  # metre, dunya yaricapi
            dlat = (dy / R) * (180.0 / math.pi)
            dlon = (dx / (R * math.cos(math.radians(origin_lat)))) * (180.0 / math.pi)

            start = (origin_lat, origin_lon, self.SCAN_ALTITUDE_M)
            end = (origin_lat + dlat, origin_lon + dlon, self.SCAN_ALTITUDE_M)
            return [start, end]
        except Exception as e:
            print(f"[HATA - IhaController.generate_scan_line] {e}")
            traceback.print_exc()
            return []

    # Donus (turn-around) noktalari icin yanal kaydirma mesafesi (metre).
    # Bu deger IHA'nin GERCEK donus yaricapina gore ayarlanmalidir:
    # yaklasik yaricap = hiz^2 / (9.81 * tan(max_bank_aci)).
    # Ornek: 12 m/s hizda, 30 derece bank ile ~25m yaricap cikar.
    # Varsayilan 35m (guvenlik payiyla) - GERCEK UCUS ONCESI KONTROL ET.
    TURN_OFFSET_M = 35.0

    def build_full_autonomous_mission(
        self,
        launch_lat: float,
        launch_lon: float,
        heading_deg: float = 0.0,
        land_lat: Optional[float] = None,
        land_lon: Optional[float] = None,
    ) -> List[dict]:
        """
        TAM OTONOM mission: TAKEOFF -> DONUS -> DUZ ORTA HAT TARAMA -> DONUS -> LAND.

        Sahanin tam ortasindan (Y=center_y) tek duz hat uzerinde tarama yapar.
        Eski kutu donusu/8 seklindeki rota KALDIRILDI.

        Sahada tek yapman gereken bu mission'i Mission Planner ile yukleyip
        AUTO moda alip arm etmek - kalkis, donus, tarama, donus ve inis
        KOD MUDAHALESI OLMADAN ArduPilot tarafindan sirayla yurutulur.
        Birakma (release) ayri bir olay olarak ucus SIRASINDA companion
        computer tarafindan (goruntu isleme sonucuna gore) tetiklenir;
        mission'i durdurmaz.

        Args:
            launch_lat/launch_lon: Kalkis (ve varsayilan inis) noktasi.
            heading_deg: Tarama hattinin (gidis) yonu.
            land_lat/land_lon: Farkli bir inis noktasi varsa belirt,
                belirtilmezse kalkis noktasina inilir (ayni pist varsayimi).

        Returns:
            Mission Planner'a export edilecek mission item sozlukleri listesi.
        """
        land_lat = land_lat if land_lat is not None else launch_lat
        land_lon = land_lon if land_lon is not None else launch_lon

        heading_r = math.radians(heading_deg)
        # Gidis yonu birim vektoru
        fwd_dx, fwd_dy = math.sin(heading_r), math.cos(heading_r)
        # Gidis yonune dik (saga donus) birim vektoru
        perp_dx, perp_dy = math.sin(heading_r + math.pi / 2), math.cos(heading_r + math.pi / 2)
        R = 6_371_000.0

        def offset_point(base_lat, base_lon, forward_m, lateral_m):
            dx = fwd_dx * forward_m + perp_dx * lateral_m
            dy = fwd_dy * forward_m + perp_dy * lateral_m
            dlat = (dy / R) * (180.0 / math.pi)
            dlon = (dx / (R * math.cos(math.radians(base_lat)))) * (180.0 / math.pi)
            return base_lat + dlat, base_lon + dlon

        try:
            length = self.SCAN_AREA_LENGTH_M
            width = self.SCAN_AREA_WIDTH_M
            center_y = width / 2.0
            alt = self.SCAN_ALTITUDE_M
            app_alt = 20.0
            # Donus icin saha disina cikma mesafesi (sabit kanat donus yaricapi icin)
            turn_extend = 80.0
            
            # Hiz ayari komutu (param2 = hiz m/s)
            def speed_cmd(speed_ms):
                return {"lat": 0.0, "lon": 0.0, "alt": 0.0, "command": 178, "frame": 3, 
                        "param1": 0, "param2": speed_ms, "param3": -1, "param4": 0}

            items = [
                # 0: Home noktasi
                {"lat": launch_lat, "lon": launch_lon, "alt": 0.0, "command": 16, "frame": 0},
                
                speed_cmd(self.SCAN_SPEED_MAX_MS),
                
                # 1. KALKIS - Sahanin basindan kalkis, tarama irtifasina cik
                {"lat": offset_point(launch_lat, launch_lon, length, 0.0)[0], 
                 "lon": offset_point(launch_lat, launch_lon, length, 0.0)[1], 
                 "alt": alt, "command": 22, "frame": 3, "param1": 15.0},
                
                # 2. Saha disina cik (donus icin alan yarat)
                {"lat": offset_point(launch_lat, launch_lon, length + turn_extend, 0.0)[0], 
                 "lon": offset_point(launch_lat, launch_lon, length + turn_extend, 0.0)[1], 
                 "alt": alt, "command": 16, "frame": 3},
                
                # 3. Sahanin ortasina hizalan (Y=center_y, saha sonunun ilerisinde)
                {"lat": offset_point(launch_lat, launch_lon, length + turn_extend, center_y)[0], 
                 "lon": offset_point(launch_lat, launch_lon, length + turn_extend, center_y)[1], 
                 "alt": alt, "command": 16, "frame": 3},
                
                speed_cmd(self.SCAN_SPEED_MIN_MS),
                
                # 4. TARAMA BASLANGIÇ - Sahanin sonundan orta hatta gir
                {"lat": offset_point(launch_lat, launch_lon, length, center_y)[0], 
                 "lon": offset_point(launch_lat, launch_lon, length, center_y)[1], 
                 "alt": alt, "command": 16, "frame": 3},
                
                # 5. TARAMA BITIS - Sahanin tam ortasindan DUZ CIZGI ile git (X=length -> X=0)
                #    BU KISIM KRITIK: Tek duz hat, sahanin ortasi, 8 yok!
                {"lat": offset_point(launch_lat, launch_lon, 0.0, center_y)[0], 
                 "lon": offset_point(launch_lat, launch_lon, 0.0, center_y)[1], 
                 "alt": alt, "command": 16, "frame": 3},
                
                speed_cmd(self.SCAN_SPEED_MAX_MS),
                
                # 6. Saha gerisine cik (inis yaklasma donusu icin)
                {"lat": offset_point(launch_lat, launch_lon, -turn_extend, center_y)[0], 
                 "lon": offset_point(launch_lat, launch_lon, -turn_extend, center_y)[1], 
                 "alt": alt, "command": 16, "frame": 3},
                
                # 7. Inis hattina hizalan (Y=0, kalkis hizasina don)
                {"lat": offset_point(launch_lat, launch_lon, -turn_extend, 0.0)[0], 
                 "lon": offset_point(launch_lat, launch_lon, -turn_extend, 0.0)[1], 
                 "alt": app_alt, "command": 16, "frame": 3},
                
                # 8. INIS (Kalkis noktasina duz yaklasma ile)
                {"lat": land_lat, "lon": land_lon, "alt": 0.0, "command": 21, "frame": 3},
            ]
            return items
        except Exception as e:
            print(f"[HATA - IhaController.build_full_autonomous_mission] {e}")
            traceback.print_exc()
            return []

    def export_mission_qgc(
        self,
        mission_items: List[dict],
        filepath: str = "scan_mission.waypoints",
    ) -> bool:
        """
        TAKEOFF + WAYPOINT + LAND item'larindan olusan tam otonom mission'i
        Mission Planner'in ice aktarabildigi QGC WPL 110 formatinda dosyaya yazar.

        Kullanim: Bu dosyayi Mission Planner > Flight Plan > Open Mission
        File ile ice aktar, "Write" ile Pixhawk'a yukle. Sahada tek yapman
        gereken AUTO moda alip arm etmek - kalkis/tarama/inis KOD MUDAHALESI
        OLMADAN otomatik yurur.

        QGC WPL 110 satir formati (tab ile ayrilmis):
          index  current  frame  command  param1  param2  param3  param4
          lat  lon  alt  autocontinue
        """
        try:
            lines = ["QGC WPL 110"]
            for i, item in enumerate(mission_items):
                current = 1 if i == 0 else 0
                p1 = item.get("param1", 0)
                p2 = item.get("param2", 0)
                p3 = item.get("param3", 0)
                p4 = item.get("param4", 0)
                lines.append(
                    f"{i}\t{current}\t{item['frame']}\t{item['command']}\t"
                    f"{p1}\t{p2}\t{p3}\t{p4}\t"
                    f"{item['lat']:.7f}\t{item['lon']:.7f}\t{item['alt']:.1f}\t1"
                )
            with open(filepath, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(f"[IHA] Otonom mission dosyasi yazildi: {filepath} ({len(mission_items)} item)")
            print("[IHA] Mission Planner > Flight Plan > Open Mission File ile yukle, Write et.")
            print("[IHA] Sahada: AUTO moda al, arm et - kalkis/tarama/inis otomatik yurur.")
            return True
        except Exception as e:
            print(f"[HATA - IhaController.export_mission_qgc] {e}")
            traceback.print_exc()
            return False

    def upload_and_start_mission(self, mission_items: List[dict]) -> bool:
        """
        Gorevi (Mission) dogrudan araca yukler, AUTO moda alir ve ARM eder.
        Test kodundaki gibi Mission Planner kullanmaya gerek kalmadan TAM OTONOM baslatir.
        """
        if not self._conn:
            print("[IHA] Baglanti yok, gorev yuklenemez.")
            return False
            
        print("\n[IHA] Gorev (Mission) araca otomatik yukleniyor...")
        self._pause_telemetry = True
        try:
            # 1. Eski gorevi temizle
            self._conn.mav.mission_clear_all_send(self._conn.target_system, self._conn.target_component)
            self._conn.recv_match(type='MISSION_ACK', blocking=True, timeout=2.0)
            
            count = len(mission_items)
            self._conn.mav.mission_count_send(self._conn.target_system, self._conn.target_component, count)
            
            # 2. Waypoint'leri tek tek gonder
            for i in range(count):
                msg = self._conn.recv_match(type=['MISSION_REQUEST_INT', 'MISSION_REQUEST'], blocking=True, timeout=5.0)
                if not msg:
                    print(f"[IHA-HATA] Arac {i}. waypoint'i istemedi. (Zaman asimi)")
                    return False
                
                req_seq = msg.seq
                item = mission_items[req_seq]
                current = 1 if req_seq == 0 else 0
                
                self._conn.mav.mission_item_int_send(
                    self._conn.target_system,
                    self._conn.target_component,
                    req_seq,
                    item['frame'],
                    item['command'],
                    current,
                    1, # autocontinue
                    float(item.get('param1', 0.0)),
                    float(item.get('param2', 0.0)),
                    float(item.get('param3', 0.0)),
                    float(item.get('param4', 0.0)),
                    int(item['lat'] * 1e7),
                    int(item['lon'] * 1e7),
                    float(item['alt'])
                )
                
            # 3. ACK bekle
            msg = self._conn.recv_match(type='MISSION_ACK', blocking=True, timeout=5.0)
            if msg and msg.type == 0:
                print("[IHA] Gorev basariyla YUKLENDI!")
                
                # 4. Modu AUTO yap
                print("[IHA] Ucus modu AUTO yapiliyor...")
                mode_id = self._conn.mode_mapping().get('AUTO', 10)
                self._conn.mav.set_mode_send(
                    self._conn.target_system,
                    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    mode_id
                )
                
                # 5. ARM et
                print("[IHA] Arac ARM ediliyor (Motorlar Calistiriliyor)...")
                self._conn.mav.command_long_send(
                    self._conn.target_system,
                    self._conn.target_component,
                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                    0, 1, 0, 0, 0, 0, 0, 0
                )
                
                self.state = IhaState.SCANNING
                print("[IHA] TAM OTONOM GOREV BASLADI! (Kalkis -> Tarama -> Inis)")
                self._pause_telemetry = False
                return True
            else:
                print(f"[IHA-HATA] Gorev yukleme basarisiz. ACK: {msg}")
                self._pause_telemetry = False
                return False
                
        except Exception as e:
            print(f"[IHA-HATA] Gorev yuklenirken hata: {e}")
            traceback.print_exc()
            self._pause_telemetry = False
            return False

    # ── Birakma Mantigi ───────────────────────────────────────────────────────

    def can_release(self) -> Tuple[bool, str]:
        """
        Birakma icin guvenlik sartlarini kontrol eder.

        Returns:
            (uygun_mu, sebep) - uygun degilse sebep aciklamasi doner.
        """
        t = self.get_telemetry()
        if abs(t["roll"]) > self.RELEASE_MAX_ROLL_DEG:
            return False, f"Roll fazla: {t['roll']:.1f} deg"
        if abs(t["pitch"]) > self.RELEASE_MAX_PITCH_DEG:
            return False, f"Pitch fazla: {t['pitch']:.1f} deg"
        if not (self.RELEASE_MIN_ALT_M <= t["alt_rel"] <= self.RELEASE_MAX_ALT_M):
            return False, f"Irtifa uygun degil: {t['alt_rel']:.1f} m"
        if t["battery_pct"] < self.LOW_BATTERY_PCT:
            return False, f"Batarya dusuk: {t['battery_pct']:.0f}%"
        if self._released:
            return False, "Zaten birakildi"
        return True, "OK"

    def release_drone(self) -> bool:
        """
        Guvenlik sartlari saglaniyorsa birakma servosunu tetikler.

        Bu, drone'un fiziksel olarak ayrilmasini saglayan MAV_CMD_DO_SET_SERVO
        komutudur (AUX kanalindan PWM). Kablo/GPIO gerekmez, mevcut MAVLink
        baglantisi uzerinden gonderilir.
        """
        ok, reason = self.can_release()
        if not ok:
            print(f"[IHA] Birakma reddedildi: {reason}")
            return False

        self.state = IhaState.TARGET_FOUND
        try:
            if MAVLINK_OK and self._conn:
                self._conn.mav.command_long_send(
                    self._conn.target_system,
                    self._conn.target_component,
                    mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                    0,
                    self.RELEASE_SERVO_CHANNEL,
                    self.RELEASE_PWM_OPEN,
                    0, 0, 0, 0, 0,
                )
            else:
                print("[IHA] Simulasyon: servo tetiklendi (gercek komut yok).")

            self.state = IhaState.RELEASING
            self._released = True
            print(f"[IHA] Birakma komutu gonderildi (kanal {self.RELEASE_SERVO_CHANNEL}, PWM {self.RELEASE_PWM_OPEN}).")

            # Agirlik/CG degisimi sonrasi kisa stabilizasyon bekle
            self.state = IhaState.POST_RELEASE
            time.sleep(self.POST_RELEASE_STABILIZE_S)
            return True
        except Exception as e:
            print(f"[HATA - IhaController.release_drone] {e}")
            traceback.print_exc()
            self.state = IhaState.EMERGENCY
            self._emergency_reason = str(e)
            return False

    # ── Gorev Sonu ─────────────────────────────────────────────────────────────

    def return_and_land(self) -> bool:
        """
        YEDEK/MANUEL OVERRIDE: Normal akiste mission zaten LAND item'i
        icerdigi icin bu fonksiyonu cagirmana GEREK YOK - IHA tarama
        hattini bitirince otomatik olarak LAND'a gecer. Bu fonksiyon
        sadece beklenmedik bir durumda (erken inis gerekirse) manuel
        RTL tetiklemek icindir.
        """
        try:
            self._set_mode("RTL")
            self.state = IhaState.RETURN_LAND
            print("[IHA] Manuel RTL tetiklendi (override).")
            return True
        except Exception as e:
            print(f"[HATA - IhaController.return_and_land] {e}")
            traceback.print_exc()
            return False

    def _set_mode(self, mode_name: str) -> bool:
        if not MAVLINK_OK or not self._conn:
            print(f"[IHA] Simulasyon mod degisimi: {mode_name}")
            return True
        try:
            mode_id = self._conn.mode_mapping().get(mode_name)
            if mode_id is None:
                print(f"[IHA] Bilinmeyen mod: {mode_name}")
                return False
            self._conn.mav.set_mode_send(
                self._conn.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id,
            )
            return True
        except Exception as e:
            print(f"[HATA - IhaController._set_mode] {e}")
            traceback.print_exc()
            return False


if __name__ == "__main__":
    # Test (config.yaml'daki portu kullanir)
    iha = IhaController(port=None) # Port None ise yamldan ceker
    iha.start()
    mission = iha.build_full_autonomous_mission(
        launch_lat=39.9, launch_lon=32.6, heading_deg=0.0,
    )
    print(f"Uretilen mission item sayisi: {len(mission)} (Box Turn Rotasi)")
    iha.export_mission_qgc(mission, filepath="scan_mission.waypoints")
    
    # ---------------------------------------------------------
    # TEST ICIN OTONOM BASLATMA (Eski manuel islem yerine)
    # ---------------------------------------------------------
    # Eger baglanti kurulduysa ve gercekten ucsun istiyorsaniz:
    if iha._telem.get("connected", False):
        iha.upload_and_start_mission(mission)
    else:
        print("[IHA] Baglanti kurulamadigi icin gorev otomatik baslatilamadi.")
        
    print("Birakma uygun mu (yerde, beklenen False):", iha.can_release())
    
    # Uygulamanin kapanmasini onlemek icin bekle
    import time
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        iha.stop()

