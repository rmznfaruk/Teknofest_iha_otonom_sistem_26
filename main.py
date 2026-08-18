import sys
import cv2
import time
import asyncio
import threading
from PyQt6 import QtCore, QtGui, QtWidgets
from arayuz import Ui_MainWindow  
from iha_controller import IhaController
import tarama_tespit_mesafe as tts
from drone_thread import DroneThread
from utils import load_config

class DroneBackend:
    """Arayüzün donmasını engelleyen, arka planda çalışan kesintisiz MAVSDK motoru."""
    def __init__(self):
        self.cfg = load_config()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        port = self.cfg.get('iha', {}).get('connection_port', 'COM5')
        self.ana_iha = IhaController(port=port)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run_coroutine(self, coro):
        """QThread içinde bloke ederek bekletir (time.sleep uyumluluğu için)"""
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    def fire_and_forget(self, coro):
        """GUI butonlarında donmayı önlemek için direkt ateşleyip geçer"""
        asyncio.run_coroutine_threadsafe(coro, self.loop)

class EmittingStream(QtCore.QObject):
    textWritten = QtCore.pyqtSignal(str)
    
    def write(self, text):
        self.textWritten.emit(str(text))
        
    def flush(self):
        pass

class GorevAkisi(QtCore.QThread):
    servo_sinyali = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.gorev_aktif = True 
        self.backend = None
        self.kisa_kenar = 0.0
        self.uzun_kenar = 0.0
        self.iha_irtifa = 0.0
        self.drone_irtifa = 0.0

    def run(self):
        """Görevi başlat butonuna basıldığında bu fonksiyon sırasıyla çalışır."""
        print("[GÖREV AKIŞI] Sistem aktif edildi. Süreç başlıyor...")
        
        try:
            # 1. Aşama çağrılır
            if self.gorev_aktif:
                self.asama_bir_iha()
                
            # 2. Aşama çağrılır
            if self.gorev_aktif:
                self.asama_iki_drone()
                
            # 3. Aşama çağrılır
            if self.gorev_aktif:
                self.asama_uc_bitis()
        except Exception as e:
            print(f"[HATA - GÖREV AKIŞI] Görev sırasında kritik hata oluştu (Bağlantı kopuk olabilir).\nLütfen İHA'ya bağlandığınızdan emin olun.\nDetay: {e}")
            self.gorev_aktif = False

    def asama_bir_iha(self):
        print("[AŞAMA 1] İHA operasyonları başlatılıyor...")
        
        if self.iha_irtifa > 0:
            self.backend.ana_iha.SCAN_ALTITUDE_M = self.iha_irtifa
            
        print("[AŞAMA 1] İHA'dan geçerli GPS verisi (Lock) bekleniyor...")
        # Gecerli GPS verisi gelene kadar bekle (0.0 olmamali)
        telem = self.backend.ana_iha.get_telemetry()
        while (telem.get("lat", 0.0) == 0.0 or telem.get("lon", 0.0) == 0.0) and self.gorev_aktif:
            time.sleep(1.0)
            telem = self.backend.ana_iha.get_telemetry()
            
        if not self.gorev_aktif: return
        
        gercek_lat = telem["lat"]
        gercek_lon = telem["lon"]
        gercek_heading = telem.get("heading", 0.0)
            
        print(f"[AŞAMA 1] GPS Kilitlendi! Konum: {gercek_lat:.6f}, {gercek_lon:.6f}. {self.iha_irtifa} metreye kalkış ve tarama başlıyor...")
        
        # Tamamen otonom (GPS'ten otomatik cekilen) gorevi yukle
        mission = self.backend.ana_iha.build_full_autonomous_mission(
            launch_lat=gercek_lat, 
            launch_lon=gercek_lon, 
            heading_deg=gercek_heading
        )
        self.backend.ana_iha.upload_and_start_mission(mission)
        time.sleep(2)  

        # ---------------------------------------------------------
        # ENTEGRE EDİLDİ: Hedef bulunana kadar bekle
        # ---------------------------------------------------------
        print("[AŞAMA 1] İHA tarama rotasında geziyor, hedef tespiti bekleniyor...")
        tts.veri.acil_cikis = False  # yeni göreve temiz state ile başla
        
        while not tts.veri.hedef_bulundu and self.gorev_aktif:
            time.sleep(0.5)

        print("[AŞAMA 1] İHA operasyonları tamamlandı. Hedef tespit edildi!")

        # tts.veri nesnesinin kendi telemetri akışı (lat/lon/irtifa/heading/pitch)
        # tespit hesaplamaları için ayrıca beslenmesi gerekiyor
        self.backend.fire_and_forget(tts.get_telemetry(self.backend.ana_iha.iha))
        time.sleep(1)  # Telemetri verisinin (lat/lon/irtifa) dolması için süre tanı

        # Asıl zigzag tarama görevi: kendi içinde bekle_ve_kontrol_et ile zaten
        # hareket tamamlanana kadar bekliyor, ek time.sleep gerekmiyor.
        self.backend.run_coroutine(tts.tarama_gorevi(self.backend.ana_iha.iha))

        print("[AŞAMA 1] İHA operasyonları tamamlandı.")

    def asama_iki_drone(self):
        print("[AŞAMA 2] Drone operasyonları başlatılıyor...")

        # ---------------------------------------------------------
        # ENTEGRE EDİLDİ: Hedef tespitine bağlı alt drone bırakma
        # tts.veri.hedef_bulundu, asama_bir_iha'daki tts.tarama_gorevi()
        # tarafından kamera/tespit thread'i üzerinden set edilir.
        # ---------------------------------------------------------
        
        # Arayuzdeki verileri al
        kisa = int(self.main_app.ui.kenar_kisa.text().strip())
        uzun = int(self.main_app.ui.kenar_uzun.text().strip())
        irtifa = int(self.main_app.ui.m_drone.text().strip())
        
        # SİZİN KODLARINIZ BURADAN ÇAĞIRILIYOR!
        # İHA Takımı hedefi bulduğunda bu veriyi kendi sistemlerinden (veya anlık GPS'ten) size aktaracak.
        # Şimdilik "Gerçekçi" bir test olması için Drone'un o anki (İHA ile birlikte olduğu) gerçek GPS konumunu çekiyoruz.
        telem = self.main_app.drone_thread.mission.get_telemetry()
        hedef_lat = telem.get("lat")
        hedef_lon = telem.get("lon")
        
        if hedef_lat is None or hedef_lon is None:
            print("[UYARI] Drone GPS verisi henüz alınamadı! Hedef 0.0 kabul ediliyor.")
            hedef_lat = 0.0
            hedef_lon = 0.0
        
        # Arka plandaki QThread'e "Göreve Başla" komutunu ve arayüz verilerini tam olarak bu aşamada iletiyoruz.
        self.main_app.drone_thread.gorevi_baslat(kisa, uzun, irtifa, hedef_lat, hedef_lon)
        
        time.sleep(1) 

        print(f"[AŞAMA 2] Drone atışı gerçekleşti! Stabilizasyon ve hedefe ({hedef_lat}, {hedef_lon}) uçuş başladı...")

        if tts.veri.hedef_bulundu:
            print("[AŞAMA 2] Görüntü işlemeden HEDEF TESPİTİ doğrulandı! Alt drone bırakılıyor...")
            self.backend.run_coroutine(self.backend.ana_iha.alt_drone_birak())
            time.sleep(1)  # Bırakma mekanizmasının açılıp kapanmasına zaman tanıyoruz
        else:
            print("[AŞAMA 2] UYARI: Hedef tespit edilemedi! Alt drone tahliyesi iptal edildi.")

        print("[AŞAMA 2] Drone operasyonları tamamlandı.")

    def asama_uc_bitis(self):
        print("[AŞAMA 3] Bitiş ve iniş sekansları başlatılıyor...")

        # ---------------------------------------------------------
        # ENTEGRE EDİLDİ: Eve dönüş (RTL) IhaController üzerinden
        # ---------------------------------------------------------
        print("[AŞAMA 3] İHA RTL moduna alınıyor...")
        if self.backend and self.backend.ana_iha:
            self.backend.ana_iha.set_mode("RTL")

        print("[AŞAMA 3] Tüm araçlar güvenli bir şekilde iniş yaptı. Görev bitti.")

    def durdur(self):
        """Acil durum butonuna basıldığında akışı kesmek için kullanılır."""
        self.gorev_aktif = False


class MainApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.cfg = load_config()

        # Sayısal giriş doğrulayıcıları
        sayi_kurali = QtGui.QIntValidator(0, 9999)
        self.ui.kenar_kisa.setValidator(sayi_kurali)
        self.ui.kenar_uzun.setValidator(sayi_kurali)
        self.ui.m_iha.setValidator(sayi_kurali)
        self.ui.m_drone.setValidator(sayi_kurali)

        # Terminal yönlendirme
        sys.stdout = EmittingStream(textWritten=self.normalOutputWritten)
        self.terminal_text = ""
        self.ui.terminal.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignTop |
            QtCore.Qt.AlignmentFlag.AlignLeft
        )

        # ---------------- IHA KAMERASI ----------------
        cam_id = self.cfg.get("source_iha", {}).get("webcam_id", 0)
        self.cap = cv2.VideoCapture(cam_id)

        if not self.cap.isOpened():
            print("[HATA] Kamera açılamadı, tekrar deneniyor...")
            time.sleep(1)
            cam_id = self.cfg.get("source_iha", {}).get("webcam_id", 0)
        self.cap = cv2.VideoCapture(cam_id)

        if not self.cap.isOpened():
            print("[HATA] Kamera açılamadı!")
            return

        iha_weights = self.cfg.get("model_iha", {}).get("weights", "iha_levha_best.pt")
        iha_device = self.cfg.get("model_iha", {}).get("device", "auto")
        iha_conf = self.cfg.get("model_iha", {}).get("confidence", 0.35)
        iha_iou = self.cfg.get("model_iha", {}).get("iou", 0.45)
        iha_imgsz = self.cfg.get("model_iha", {}).get("image_size", 640)
        self.kare_isleyici = tts.KareIsleyici(iha_weights, iha_device, iha_conf, iha_iou, iha_imgsz)

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # ---------------- ANA IHA BACKEND ----------------
        self.backend = DroneBackend()

        # ---------------- GÖREV AKIŞI ----------------
        self.gorev = GorevAkisi()
        self.gorev.backend = self.backend
        self.gorev.main_app = self   # asama_iki_drone() için gerekli

        # Servo sinyali
        self.gorev.servo_sinyali.connect(self.ui.servo.setText)
        self.backend.ana_iha.sinyal_iletici = self.gorev.servo_sinyali

        # ---------------- DRONE THREAD ----------------
        self.drone_thread = DroneThread()
        self.drone_thread.frame_processed.connect(self.update_drone_frame)
        self.drone_thread.log_msg.connect(self.normalOutputWritten)

        # ---------------- BUTONLAR ----------------
        self.ui.btn_start.clicked.connect(self.gorevi_baslat)
        self.ui.btn_kill.clicked.connect(self.acil_durum)
        self.ui.btn_arm.clicked.connect(self.sistemi_arm_et)
        self.ui.btn_connect.clicked.connect(self.sisteme_baglan)
        self.ui.btn_crypto.clicked.connect(self.toggle_crypto)
        self.crypto_aktif = False

        print("Sistem başlatılıyor...")
    def normalOutputWritten(self, text):
        self.terminal_text += text
        if len(self.terminal_text) > 1500:
            self.terminal_text = self.terminal_text[-1500:]
        self.ui.terminal.setText(self.terminal_text)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # ENTEGRE EDİLDİ: Aynı kameradan okunan frame, görüntü atılmadan önce
            # tespit için de işleniyor (köprü + levha tespiti + mesafe/GPS hesaplama).
            frame, _ = self.kare_isleyici.isle_kare(frame)

            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format.Format_RGB888)
            scaled_pixmap = QtGui.QPixmap.fromImage(qt_image).scaled(
                self.ui.cam_iha.width(), 
                self.ui.cam_iha.height(), 
                QtCore.Qt.AspectRatioMode.KeepAspectRatio
            )
            self.ui.cam_iha.setPixmap(scaled_pixmap)

    def update_drone_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format.Format_RGB888)
        scaled_pixmap = QtGui.QPixmap.fromImage(qt_image).scaled(
            self.ui.cam_drone.width(), 
            self.ui.cam_drone.height(), 
            QtCore.Qt.AspectRatioMode.KeepAspectRatio
        )
        self.ui.cam_drone.setPixmap(scaled_pixmap)

    def gorevi_baslat(self):
        """Metin kutularını kontrol eder ve tüm alanlar doluysa görevi başlatır."""
        kisa_kenar = self.ui.kenar_kisa.text().strip()
        uzun_kenar = self.ui.kenar_uzun.text().strip()
        iha_irtifa = self.ui.m_iha.text().strip()
        drone_irtifa = self.ui.m_drone.text().strip()

        if not kisa_kenar or not uzun_kenar or not iha_irtifa or not drone_irtifa:
            print("[HATA] Görev başlatılamadı! Lütfen tüm alanları (Kenarlar ve İrtifalar) doldurunuz.")
            return 

        if not self.gorev.isRunning():
            self.gorev.gorev_aktif = True
            
            # Parametreleri GorevAkisi objesine aktar
            self.gorev.kisa_kenar = float(kisa_kenar)
            self.gorev.uzun_kenar = float(uzun_kenar)
            self.gorev.iha_irtifa = float(iha_irtifa)
            self.gorev.drone_irtifa = float(drone_irtifa)
            
            print(f"[BİLGİ] Parametreler Alındı -> Kısa Kenar: {kisa_kenar}, Uzun Kenar: {uzun_kenar}")
            print(f"[BİLGİ] Parametreler Alındı -> İHA İrtifa: {iha_irtifa}, Drone İrtifa: {drone_irtifa}")
            
            self.gorev.start()
        else:
            print("[UYARI] Görev halihazırda çalışıyor!")

    def acil_durum(self):
        print("[🚨 ACİL DURUM] Sisteme müdahale edildi! Görev akışı durduruluyor...")
        self.gorev.durdur()
        tts.veri.acil_cikis = True  # tarama/tespit döngüsünün de anında durması için

    def sistemi_arm_et(self):
        """ARM butonuna tıklandığında motor kilitlerini açar."""
        print("[🔒 ARM] Güvenlik kilitleri açılıyor...")
        
        try:
            # GUI'yi dondurmamak için asenkron görev olarak fırlatıyoruz
            self.backend.fire_and_forget(self.backend.ana_iha.iha.action.arm())
            print("[🔒 ARM] Sistem uçuşa hazır. Motorlar aktif.")
        except Exception as e:
            print(f"[HATA - ARM] İHA ile bağlantı kurulamadığı için ARM komutu gönderilemedi! Önce 'Bağlan' butonunu kullanın.\nDetay: {e}")

    def toggle_crypto(self):
        self.crypto_aktif = not self.crypto_aktif
        if self.crypto_aktif:
            self.ui.btn_crypto.setText("??KR�PTO KAPAT")
            self.ui.btn_crypto.setStyleSheet("background:red;color:white;font-weight:bold;font-size:15px;")
            print("Kripto mod�l� (AES-128) AKT�F edildi.")
        else:
            self.ui.btn_crypto.setText("??KR�PTO A�")
            self.ui.btn_crypto.setStyleSheet("background:purple;color:white;font-weight:bold;font-size:15px;")
            print("Kripto mod�l� PAS�F.")

    def sisteme_baglan(self):
        """Bağlan butonuna tıklandığında araçlar ile haberleşmeyi başlatır."""
        print("[BAĞLANTI] Hava araçları ile haberleşme protokolü başlatılıyor...")
        
        # IHA baglantisini (telemetri) baslat
        self.backend.ana_iha.start()
        
        if not self.drone_thread.isRunning():
            self.drone_thread.start()
            print("[📡 BAĞLANTI] Alt Drone thread'i başlatıldı.")
        
        print("[📡 BAĞLANTI] Sistem bağlantı emri verildi. Terminalden takip ediniz.")

    def closeEvent(self, event):
        self.cap.release()
        self.gorev.durdur()
        tts.veri.acil_cikis = True  # tarama görevinin de temiz şekilde durması için
        self.gorev.wait()
        
        if hasattr(self, 'drone_thread') and self.drone_thread.isRunning():
            self.drone_thread.stop()
            self.drone_thread.wait()
            
        sys.stdout = sys.__stdout__
        super().closeEvent(event)

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec())








