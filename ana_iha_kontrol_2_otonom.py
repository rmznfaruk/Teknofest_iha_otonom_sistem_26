import asyncio
import csv
import time
import math
import yaml
import os
import time
import asyncio
import yaml
import serial.tools.list_ports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(BASE_DIR, "config.yaml")

from enum import Enum
from mavsdk import System
from mavsdk.offboard import VelocityNedYaw
from mavsdk.telemetry import FlightMode
from mavsdk.action import ActionError


# ---------------------------------------------------------
# DURUM MAKİNESİ (STATE MACHINE)
# ---------------------------------------------------------
class İhaDurumu(Enum):
    BEKLEME = "BEKLEME"
    KALKIS = "KALKIŞ"
    ARAMA = "ARAMA"
    TAARRUZ = "TAARRUZ"
    PUSU = "PUSU"
    RTL = "EVE DÖNÜŞ"


class PistenKalkanAnaIha:
    """
    TEKNOFEST 2026 - GÖREV 2: ANA İHA (MOTHERSHIP) UÇUŞ BİLGİSAYARI
    Endüstriyel Sürüm: Failsafe, Servo Tetikleyici, Canlı Telemetri HUD
    """

    def __init__(self, gercek_ucus="otomatik", config_yolu=DEFAULT_CONFIG, sinyal_iletici=None):
        self.iha = System()
        self.sinyal_iletici = sinyal_iletici
        self.aktif_durum = İhaDurumu.BEKLEME
        self.hazir_mi = False

        # Otonomi ve Telemetri Verileri
        self.ev_enlem = 0.0
        self.ev_boylam = 0.0
        self.anlik_enlem = 0.0
        self.anlik_boylam = 0.0
        self.anlik_irtifa = 0.0
        self.pil_yuzdesi = 100.0
        self.anlik_hiz = 0.0

        # Konfigürasyon Yükleme
        self.config = self._config_yukle(config_yolu)

        # Simülasyon veya gerçek uçuş portu ayarlama
        if gercek_ucus == "otomatik" or gercek_ucus is True:
            otomatik_com = self._otomatik_port_bul()
            if otomatik_com:
                self.baglanti_adresi = f"serial://{otomatik_com}:57600"
                print(f"\n[INIT] 🚀 Gerçek Uçuş Modu Aktif. Port: {self.baglanti_adresi}")
            else:
                self.baglanti_adresi = "tcp://127.0.0.1:5762"
                print(f"\n[INIT] 💻 Pixhawk bulunamadı. Simülasyon (SITL) Moduna Geçildi. Adres: {self.baglanti_adresi}")
        else:
            self.baglanti_adresi = "tcp://127.0.0.1:5762"
            print(f"\n[INIT] 💻 Zorunlu Simülasyon Modu Aktif. Adres: {self.baglanti_adresi}")

        self.log_dosyasi = "ana_iha_kara_kutu.csv"
        self._log_dosyasini_hazirla()

    # config.yaml dosyasını yükler veya varsayılanları döndürür
    def _config_yukle(self, yol):
        varsayilanlar = {
            "ucus": {"ucus_hizi": 18.0, "arama_hizi": 15.0, "kalkis_irtifasi": 40.0, "geofence_yaricap_m": 300.0},
            "gorev": {"taarruz_birakma_mesafesi": 25.0, "kopru_bekleme_irtifa": 45.0, "kopru_zaman_asimi": 90},
            "guvenlik": {"minimum_pil": 20.0}
        }
        if os.path.exists(yol):
            with open(yol, "r", encoding="utf-8") as dosya:
                print(f"[SYSTEM] ✅ {yol} başarıyla yüklendi.")
                yuklenen = yaml.safe_load(dosya) or {}
                for k, v in yuklenen.items():
                    if isinstance(v, dict) and k in varsayilanlar:
                        varsayilanlar[k].update(v)
                    else:
                        varsayilanlar[k] = v
                return varsayilanlar
        print(f"[SYSTEM] ⚠️ {yol} bulunamadı! Mutlak güvenlik varsayılanları devrede.")
        return varsayilanlar

    # portları tarar ve ilk Pixhawk portunu döndürür
    def _otomatik_port_bul(self):
        portlar = serial.tools.list_ports.comports()
        return portlar[0].device if portlar else None

    # Kara Kutu Log Dosyasını hazırlar ve başlık satırını yazar
    def _log_dosyasini_hazirla(self):
        with open(self.log_dosyasi, mode="w", newline="", encoding="utf-8") as dosya:
            yazici = csv.writer(dosya)
            yazici.writerow(["Zaman", "Mod", "İrtifa(m)", "Hız(m/s)", "Mesafe(Home)", "Pil"])

    # Mesafe Hesaplama (Haversine Formülü)
    def _mesafe_hesapla(self, en1, boy1, en2, boy2):
        R = 6371e3
        f_en, f_boy = math.radians(en2 - en1), math.radians(boy2 - boy1)
        a = math.sin(f_en / 2) ** 2 + math.cos(math.radians(en1)) * math.cos(math.radians(en2)) * math.sin(
            f_boy / 2) ** 2
        return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

    # =====================================================================
    # ASENKRON GÜVENLİK (FAILSAFE) VE CANLI TELEMETRİ GÖREVLERİ
    # =====================================================================
    
    # canlı telemetri HUD'yi terminalde her 3 saniyede bir günceller
    async def _canli_telemetri_hud(self):
        """Terminalde uçağın durumunu her 3 saniyede bir raporlayan komuta ekranı."""
        while True:
            if self.hazir_mi and self.aktif_durum != İhaDurumu.BEKLEME:
                evden_uzaklik = self._mesafe_hesapla(self.ev_enlem, self.ev_boylam, self.anlik_enlem, self.anlik_boylam)
                print(
                    f"📡 [TELEMETRİ] MOD: {self.aktif_durum.value} | İRTİFA: {self.anlik_irtifa}m | HIZ: {self.anlik_hiz}m/s | MESAFE: {int(evden_uzaklik)}m | PİL: %{self.pil_yuzdesi}")
            await asyncio.sleep(3)

    # sistem monitoru, geofence(sanal sınırlar) ihlallerini ve kara kutu loglamasını izler
    async def _sistem_monitoru(self):
        """Geofence ihlallerini ve Kara Kutu yazımını izler."""
        asyncio.create_task(self._konum_izle())
        asyncio.create_task(self._canli_telemetri_hud())

        while True:
            if self.hazir_mi:
                try:
                    evden_uzaklik = self._mesafe_hesapla(self.ev_enlem, self.ev_boylam, self.anlik_enlem,
                                                         self.anlik_boylam)
                    max_uzaklik = self.config["ucus"]["geofence_yaricap_m"]

                    # Mutlak Geofence Koruması
                    if self.ev_enlem != 0.0 and self.ev_boylam != 0.0:
                        if evden_uzaklik > max_uzaklik and self.aktif_durum != İhaDurumu.RTL:
                            print(
                                f"\n🚨 [FATAL ERROR] GEOFENCE İHLALİ! Uçak sınırları aştı ({int(evden_uzaklik)}m). Acil RTL protokolü başlatılıyor.")
                            await self.acil_durum_rtl(sebep="Geofence İhlali", zorunlu=True)

                    # Kara Kutu Loglama
                    with open(self.log_dosyasi, mode="a", newline="", encoding="utf-8") as dosya:
                        yazici = csv.writer(dosya)
                        yazici.writerow(
                            [time.strftime("%H:%M:%S"), self.aktif_durum.value, self.anlik_irtifa, self.anlik_hiz,
                             int(evden_uzaklik), self.pil_yuzdesi])
                except Exception as e:
                    pass  # Loglama çökse bile uçuş etkilenmez
            await asyncio.sleep(1)

    # konum telemetrisi, GPS verilerini sürekli izler ve başlangıç konumunu sabitler
    async def _konum_izle(self):
        try:
            async for konum in self.iha.telemetry.position_velocity_ned():
                self.anlik_enlem = konum.position.latitude_deg
                self.anlik_boylam = konum.position.longitude_deg
                self.anlik_irtifa = round(konum.position.relative_altitude_m, 2)
                self.anlik_hiz = round(math.sqrt(konum.velocity.north_m_s ** 2 + konum.velocity.east_m_s ** 2), 2)

                # Ev konumunu ilk geçerli GPS verisinde sabitle
                if self.ev_enlem == 0.0 and self.anlik_enlem != 0.0:
                    self.ev_enlem = self.anlik_enlem
                    self.ev_boylam = self.anlik_boylam
        except Exception as e:
            print(f"⚠️ [SENSÖR UYARISI] Konum telemetrisi anlık koptu: {e}")

    # batarya ve bağlantı izleme fonksiyonu, pil seviyesini ve bağlantı durumunu sürekli izler
    async def _batarya_ve_baglanti_izle(self):
        try:
            async for pil in self.iha.telemetry.battery():
                self.pil_yuzdesi = round(pil.remaining_percent * 100, 1)
                if self.pil_yuzdesi < self.config["guvenlik"]["minimum_pil"] and self.aktif_durum != İhaDurumu.RTL:
                    print(
                        f"\n🔋 [KRİTİK UYARI] Batarya seviyesi %{self.pil_yuzdesi} altına düştü. Görev emniyeti gereği RTL atılıyor.")
                    await self.acil_durum_rtl(sebep="Düşük Batarya", zorunlu=False)
        except Exception as e:
            print(f"⚠️ [SENSÖR UYARISI] Batarya telemetrisi anlık koptu: {e}")

    # =====================================================================
    # BAŞLATMA VE UÇUŞ ÖNCESİ DONANIM DOĞRULAMA
    # =====================================================================
    
    # Otopilot ile bağlantı kurar, sensörleri kalibre eder ve GPS kilidini bekler
    async def baglan_ve_hazirlan(self):
        if not self.baglanti_adresi:
            print("🚨 [HATA] Pixhawk bağlantı portu bulunamadı!")
            return

        print(f"🔌 [BAĞLANTI] {self.baglanti_adresi} üzerinden otopilota erişiliyor...")
        try:
            await self.iha.connect(system_address=self.baglanti_adresi)

            asyncio.create_task(self._sistem_monitoru())
            asyncio.create_task(self._batarya_ve_baglanti_izle())
            asyncio.create_task(self._baglanti_monitoru_ve_kurtarma())
            await self.iha.telemetry.set_rate_position_velocity_ned(10.0)

            print("⏳ [DONANIM] Sensörlerin kalibrasyonu ve GPS kilidi (3D Fix) bekleniyor...")
            async for saglik in self.iha.telemetry.health():
                if saglik.is_global_position_ok and saglik.is_home_position_ok:
                    print("✅ [DONANIM] GPS kilitlendi. İrtifa ve Pusula verileri sağlıklı.")
                    if await self._ucus_oncesi_kontrol():
                        self.hazir_mi = True
                        print("\n=======================================================")
                        print("🚀 [KOMUTA] UÇUŞ BİLGİSAYARI ÇEVRİMİÇİ VE GÖREVE HAZIR!")
                        print("=======================================================\n")
                    break
        except Exception as e:
            print(f"🚨 [BAĞLANTI HATASI] Otopilot ile iletişim kurulamadı: {e}")

    # kalkış öncesi kritik parametreleri kontrol eder (RWTO_TKOFF)
    async def _ucus_oncesi_kontrol(self):
        try:
            rwto = await self.iha.param.get_param_int("RWTO_TKOFF")
            if rwto != 1:
                print("🚨 [PRE-FLIGHT HATA] Pixhawk 'Runway Takeoff' parametresi kapalı. Uçak pistten kalkamaz!")
                return False
            return True
        except Exception as e:
            print(f"⚠️ [PRE-FLIGHT UYARI] Parametreler doğrulanamadı. (SITL ortamında olabilir): {e}")
            return True

    # =====================================================================
    # OPERASYONEL GÖREV FONKSİYONLARI (STATE MACHINE)
    # =====================================================================
    
    # otonom kalkış fonksiyonu, İHA'yı pistten otonom olarak kalkışa hazırlar
    async def pistten_otonom_kalkis(self):
        if not self.hazir_mi:
            print("⚠️ [SİSTEM REDDİ] İHA uçuşa hazır değil. Kalkış komutu iptal edildi.")
            return

        self.aktif_durum = İhaDurumu.KALKIS
        hedef_irtifa = self.config["ucus"]["kalkis_irtifasi"]

        try:
            print(f"\n🛫 [{self.aktif_durum.value}] Otonom kalkış prosedürü başlatıldı. Piste çıkılıyor.")
            await self.iha.action.arm()
            print("⚙️ [MOTORLAR] Arm edildi, pervaneler dönüyor.")

            await self.iha.action.set_takeoff_altitude(hedef_irtifa)
            await self.iha.action.takeoff()

            # Hedef irtifaya ulaşana kadar bekle
            while self.anlik_irtifa < (hedef_irtifa - 2.0):
                await asyncio.sleep(1)

            self.aktif_durum = İhaDurumu.ARAMA
            print(f"✅ [GÖREV DEĞİŞİMİ] Güvenli irtifaya ulaşıldı. Yeni Mod: {self.aktif_durum.value}")
        except ActionError as hata:
            print(f"🚨 [KALKIŞ HATASI] İHA otonom kalkışı reddetti: {hata}")

    # İHA'yı belirtilen koordinatlara uçurur
    async def serbest_arama_yap(self, hedef_enlem, hedef_boylam):
        """Görüntü işleme veya ana merkez tarafından verilen tarama koordinatlarına uçar."""
        self.aktif_durum = İhaDurumu.ARAMA
        arama_hizi = self.config["ucus"]["arama_hizi"]
        try:
            print(
                f"🔍 [{self.aktif_durum.value}] Yeni tarama koordinatına ({hedef_enlem:.4f}, {hedef_boylam:.4f}) yönleniliyor.")
            await self.iha.action.set_current_speed(arama_hizi)
            await self.iha.action.goto_location(hedef_enlem, hedef_boylam, self.anlik_irtifa, 0)
        except ActionError as hata:
            print(f"🚨 [ROTA HATASI] Hedefe gidilemiyor: {hata}")

    # İHA'yı köprü çıkışında loiter(belirli bir nokta etrafında dolanma) moduna alır
    async def kopru_pususu(self, cikis_enlem, cikis_boylam):
        """Köprü çıkışında Loiter atar. Zaman aşımı olursa Görev Sürekliliği (SEARCH) moduna döner."""
        self.aktif_durum = İhaDurumu.PUSU
        bekleme_irtifa = self.config["gorev"]["kopru_bekleme_irtifa"]
        maks_sure = self.config["gorev"]["kopru_zaman_asimi"]

        print(f"\n🌉 [{self.aktif_durum.value}] Hedef köprüde! Çıkış kapısında pusu yörüngesine (Loiter) giriliyor.")

        try:
            await self.iha.action.goto_location(cikis_enlem, cikis_boylam, bekleme_irtifa, 0)
            baslangic = time.time()
            loiter_basladi = False

            while self.aktif_durum == İhaDurumu.PUSU:
                kalan_mesafe = self._mesafe_hesapla(self.anlik_enlem, self.anlik_boylam, cikis_enlem, cikis_boylam)

                if kalan_mesafe < 70.0 and not loiter_basladi:
                    try:
                        await self.iha.action.hold()  # Uçak duramayacağı için daire çizecek
                        loiter_basladi = True
                    except:
                        pass

                # ZAMAN AŞIMI: Görevi bırakma, aramaya devam et.
                gecen_sure = time.time() - baslangic
                if gecen_sure > maks_sure:
                    print(f"\n⏱️ [ZAMAN AŞIMI] Hedef {maks_sure} saniyedir köprüden çıkmadı.")
                    print("🔄 [GÖREV SÜREKLİLİĞİ] Pusu iptal. Standart arama rutinine (SEARCH) dönülüyor.")
                    self.aktif_durum = İhaDurumu.ARAMA
                    return False

                await asyncio.sleep(1)
            return True
        except ActionError as hata:
            print(f"🚨 [PUSU HATASI] Loiter moduna geçilemedi: {hata}")
            return False

    # pusu tamamlandığında taarruz moduna geçer
    def pusuyu_bitir_ve_taarruza_gec(self):
        print("\n👁️ [GÖRSEL TEMAS TEYİDİ] Hedef tespit edildi! Taarruz izni veriliyor.")
        self.aktif_durum = İhaDurumu.TAARRUZ

    # İHA'yı hedefe yönlendirir ve alt drone'u serbest bırakır
    async def dinamik_taarruz_ve_birak(self, h_enlem, h_boylam, h_irtifa):
        if self.anlik_enlem == 0.0: return False

        self.aktif_durum = İhaDurumu.TAARRUZ
        ucus_hizi = self.config["ucus"]["ucus_hizi"]
        birakma_mesafesi = self.config["gorev"]["taarruz_birakma_mesafesi"]

        print(f"\n⚔️ [{self.aktif_durum.value}] KİLİTLENME! {ucus_hizi}m/s hız ile dalış hattına girildi!")

        try:
            await self.iha.action.set_current_speed(ucus_hizi)
            await self.iha.action.goto_location(h_enlem, h_boylam, h_irtifa, 0)

            while self.aktif_durum == İhaDurumu.TAARRUZ:
                kalan_mesafe = self._mesafe_hesapla(self.anlik_enlem, self.anlik_boylam, h_enlem, h_boylam)
                
                # Yüksek hızda ping gecikmesini kompanse etmek için dinamik mesafe ofseti (Hız * Gecikme Payı 0.2sn)
                dinamik_birakma_mesafesi = birakma_mesafesi + (ucus_hizi * 0.2)

                if kalan_mesafe <= dinamik_birakma_mesafesi:
                    print(f"🎯 [BOMBA HATTI] Atış mesafesine ({dinamik_birakma_mesafesi:.1f}m) ulaşıldı.")
                    await self.alt_drone_birak()

                    self.aktif_durum = İhaDurumu.ARAMA
                    print("🚀 [KAÇIŞ MANEVRASI] Görev tamamlandı, güvenli irtifaya tırmanılıyor (Pull-up).")
                    await self.iha.action.goto_location(self.anlik_enlem, self.anlik_boylam, h_irtifa + 35.0, 0)
                    return True

                await asyncio.sleep(0.1)  # Yüksek hız, anlık kontrol
        except ActionError as hata:
            print(f"🚨 [TAARRUZ HATASI] Dalış sekansı başarısız: {hata}")
            return False

    # Taarruz modunda iken, acil durum veya çarpışma riski nedeniyle pas geçme komutu
    def taarruzu_pas_gec(self):
        if self.aktif_durum == İhaDurumu.TAARRUZ:
            print("\n⚠️ [ABORT] Çarpışma/Hata riski! Taarruz pas geçildi. Arama (SEARCH) moduna dönüldü.")
            self.aktif_durum = İhaDurumu.ARAMA

    # Donanımsal servo tetikleyicisi. Sürgüyü çeker ve halkayı serbest bırakır.
    async def alt_drone_birak(self):
        """Gerçek donanımsal servo tetikleyicisi. Sürgüyü çeker ve halkayı serbest bırakır."""
        print("💥 [MEKANİZMA] Tahliye komutu verildi. Servo motor (Sürgü) aktifleştiriliyor!")
        if self.sinyal_iletici:
            self.sinyal_iletici.emit("[SERVO] Tahliye komutu verildi. Mekanizma aktifleştiriliyor.")
            
        try:
            # PWM sinyali göndererek servoyu (sürgüyü) maksimum pozisyona çek
            await self.iha.action.set_actuator(1, 1.0)
            if self.sinyal_iletici:
                self.sinyal_iletici.emit("[SERVO] Sürgü maksimum pozisyona çekildi (Açıldı).")

            # Halkanın mekanizmadan kurtulması (serbest düşüş) için fiziksel süre tanı
            await asyncio.sleep(0.5)

            # Servoyu (sürgüyü) eski kapalı pozisyonuna getir
            await self.iha.action.set_actuator(1, -1.0)
            print("✅ [TAHLİYE BAŞARILI] Alt drone serbest bırakıldı ve sürgü kilitlendi.")
            if self.sinyal_iletici:
                self.sinyal_iletici.emit("[SERVO] Tahliye başarılı, sürgü kilitlendi.")
            return True
        except ActionError as hata:
            print(f"🚨 [DONANIM HATASI] Servo motor tetiklenemedi. Tahliye BAŞARISIZ: {hata}")
            if self.sinyal_iletici:
                self.sinyal_iletici.emit(f"[SERVO HATA] {hata}")
            return False

    # Acil durumlarda veya kritik hatalarda, İHA'yı güvenli bir şekilde eve döndürür
    async def acil_durum_rtl(self, sebep="Bilinmiyor", zorunlu=False):
        """
        Sıradan bir hata mı yoksa mutlak bir tehlike mi olduğunu analiz eden akıllı RTL.
        """
        # EĞER UÇAK TAARRUZDAYSA VE DURUM ZORUNLU DEĞİLSE (Örn: Sınırda batarya) GÖREVİ TAMAMLA!
        if self.aktif_durum == İhaDurumu.TAARRUZ and not zorunlu:
            print(f"⚠️ [GÖREV ÖNCELİĞİ] {sebep} uyarısı alındı ancak İHA taarruz hattında!")
            print("🦅 Görev tamamlanana kadar (drone bırakılana kadar) RTL ertelendi.")
            return

        self.aktif_durum = İhaDurumu.RTL
        try:
            print(f"\n🛬 [{self.aktif_durum.value}] {sebep} sebebiyle Eve Dönüş başlatıldı.")
            await self.iha.action.return_to_launch()
        except ActionError as hata:
            print(f"🚨 [RTL HATASI] Otopilot RTL komutunu reddetti: {hata}")

    # Bağlantı koparsa, İHA havada daire çizip sinyal arar ve 30 saniye boyunca sinyal gelmezse acil RTL başlatır
    async def _baglanti_monitoru_ve_kurtarma(self):
        """Bağlantı koptuğunda zamanlayıcı başlatır, 30sn gelmezse RTL atar."""
        baglanti_koptu_zaman = None

        async def durumu_izle():
            nonlocal baglanti_koptu_zaman
            async for durum in self.iha.core.connection_state():
                if not durum.is_connected:
                    baglanti_koptu_zaman = time.time()
                    print("📡 [SİNYAL KAYBI] İletişim koptu! İHA Loiter moduna geçip sinyal arıyor...")
                    try: 
                        await self.iha.action.hold() 
                    except: 
                        pass
                else:
                    if baglanti_koptu_zaman is not None:
                        print("✅ [BAĞLANTI KURTARILDI] Sinyal geri geldi. Göreve devam ediliyor.")
                        baglanti_koptu_zaman = None

        # Arka planda MAVSDK state izleyicisini başlat
        asyncio.create_task(durumu_izle())

        # Gerçek zamanlı saniye sayacı
        while True:
            if baglanti_koptu_zaman is not None:
                gecen_sure = time.time() - baglanti_koptu_zaman
                if gecen_sure > 30.0:
                    baglanti_koptu_zaman = None  # Tekrarlamaması için sıfırla
                    print("\n🚨 [KRİTİK UYARI] 30 saniye boyunca bağlantı kurulamadı!")
                    await self.acil_durum_rtl(sebep="Kalıcı Sinyal Kaybı", zorunlu=True)
            await asyncio.sleep(1)

# =====================================================================
# SİSTEMİ ATEŞLEYEN ANA BLOK (TEST İÇİN)
# =====================================================================
if __name__ == "__main__":
    # 1. Uçuş bilgisayarını oluştur (Test için simülasyon modu)
    iha_sistemi = PistenKalkanAnaIha(gercek_ucus=False)
    
    # 2. Asenkron (async) yapıyı çalıştırmak için bir döngü oluştur
    loop = asyncio.get_event_loop()
    
    try:
        # 3. İHA'yı Pixhawk'a bağla ve sistemi ayağa kaldır
        loop.run_until_complete(iha_sistemi.baglan_ve_hazirlan())
        
        # 4. Programın hemen kapanmaması için sonsuz döngüye al
        # (Bu sayede arka plandaki telemetri ve failsafe izleyicileri çalışmaya devam eder)
        loop.run_forever()
        
    except KeyboardInterrupt:
        # Terminalde CTRL+C'ye basılırsa sistemi güvenlice kapat
        print("\n[SİSTEM] Kullanıcı tarafından kapatıldı.")
    finally:
        loop.close()