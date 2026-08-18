"""
pid_controller.py
-----------------
Teknofest 2026 - Bagimsiz PID kontrolcu.
Drone'un hedefi kamera merkezinde tutmasi icin
x (yatay) ve y (dikey) eksenlerinde ayri ayri calisir.

PID Nedir?
  PID (Proportional-Integral-Derivative), bir hata sinyalinden kontrol
  cikisi ureten geri beslemeli bir kontrolcudur. Drone uygulamasinda:
  - Hata: hedefin kamera merkezinden sapma miktari (piksel veya normalize)
  - Cikis: drone'a gonderilecek hiz komutu (m/s)

  P (Oransal) : Hataya oranli tepki verir. Hata buyukse buyuk komut uretir.
  I (Integral) : Gecmis hatalarin toplamina bakar. Kucuk ama surekli sapmalari duzeltir.
  D (Turev)    : Hatanin degisim hizina bakar. Ani degisimleri onler, titresimi azaltir.

Hedefi kamera merkezinde tutmak icin hiz komutu uretir.

Kullanim:
    pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05, output_limit=2.0)
    velocity_x = pid_x.update(error_x, dt)
"""

import time
import traceback


# =============================================================================
# Tek Eksen PID Kontrolcu
# =============================================================================
# Bu sinif, TEK bir eksen (ornegin sadece x veya sadece y) icin
# PID hesaplamasi yapar. Iki eksenli kontrol icin DualAxisPID kullanilir.
# =============================================================================
class PIDController:
    """
    Tek eksen PID kontrolcu.

    Drone hedef takibinde su sekilde calisir:
    1. Her frame'de hedefin merkezden sapma hatasi (error) hesaplanir
    2. PID bu hatayi alir ve uygun hiz komutu uretir
    3. Hiz komutu Pixhawk'a gonderilir, drone hedefi merkeze alir

    Parametreler:
        kp             : Proportional (oransal) kazanc - anlk hataya tepki
        ki             : Integral kazanc - birikmis hataya tepki
        kd             : Derivative (turev) kazanc - hata degisim hizina tepki
        output_limit   : Cikis doyumu (+/- limit) - maksimum hiz siniri
        integral_limit : Integral windup siniri - I teriminin asiri buyumesini onler
        output_smoothing : Cikis yumusatma katsayisi (0-1 arasi, 1=ham cikis)
        slew_rate_limit  : Maksimum cikis degisim hizi (birim/saniye)
    """

    def __init__(
        self,
        kp: float = 0.08,
        ki: float = 0.005,
        kd: float = 0.03,
        output_limit: float = 2.0,
        integral_limit: float = 10.0,
        output_smoothing: float = 0.35,
        slew_rate_limit: float = 1.0,
    ):
        """
        Tek eksen icin PID kazanc ve guvenlik limitlerini ayarlar.

        Args:
            kp: Oransal kazanc. Buyuk deger = hizli tepki ama titresim riski.
                Kucuk deger = yavas ama kararli tepki.
            ki: Integral kazanc. Kucuk sabit hatalari duzeltir.
                Cok buyuk deger = asiri tepki (overshoot).
            kd: Turev kazanc. Ani degisimleri onler.
                Cok buyuk deger = yavas tepki.
            output_limit: Maksimum cikis degeri. Drone hizini sinirlar.
                Ilk testlerde 0.4, deneyimli ucuslarda 1.0-2.0 arasi.
            integral_limit: I teriminin toplanabilecegi max deger.
                Windup korumasi: ruzgar vb. dis etkilerde I teriminin
                asiri buyumesini onler.
            output_smoothing: Cikis yumusatma (0.0-1.0).
                0.0 = tamamen onceki deger (degismez),
                1.0 = tamamen yeni deger (ham PID cikisi).
                0.35 = %35 yeni + %65 eski (yumusak gecis).
            slew_rate_limit: Saniyede izin verilen max cikis degisimi.
                Ani hiz atlamalarini onler, motorlar icin guvenli.
        """
        try:
            # --- PID kazanc parametreleri ---
            self.kp = kp  # Proportional kazanc
            self.ki = ki  # Integral kazanc
            self.kd = kd  # Derivative kazanc

            # --- Guvenlik limitleri ---
            self.output_limit = output_limit          # Cikis doyum siniri (+/-)
            self.integral_limit = integral_limit      # Integral birikim siniri
            self.output_smoothing = output_smoothing  # EMA yumusatma katsayisi (alpha)
            self.slew_rate_limit = slew_rate_limit    # Maks cikis degisim hizi (birim/s)

            # --- Ic durum degiskenleri ---
            self._integral: float = 0.0        # Integral (birikmis hata) toplami
            self._prev_error: float = 0.0      # Onceki frame'deki hata (D terimi icin)
            self._prev_output: float = 0.0     # Onceki cikis degeri (yumusatma icin)
            self._last_time: float = time.perf_counter()  # Son guncelleme zamani
        except Exception as e:
            print(f'[HATA - PIDController.__init__] {e}')
            traceback.print_exc()
            raise

    def update(self, error: float, dt: float = None) -> float:
        """
        Hedef merkez hatasindan yumusatilmis hiz komutu hesaplar.

        Bu fonksiyon her kamera frame'inde bir kez cagrilir.
        Hesaplama sirasi:
        1. Zaman farkini (dt) hesapla
        2. P terimi: kp * error (anlik hataya oranli)
        3. I terimi: ki * integral(error*dt) (birikmis hata)
        4. D terimi: kd * d(error)/dt (hata degisim hizi)
        5. Ham cikis = P + I + D
        6. EMA yumusatma uygula
        7. Slew rate sinirla (ani degisim engeli)
        8. Output limit uygula (doyum)

        Args:
            error: Hedef - mevcut deger (piksel veya normalize).
                   Pozitif = hedef sagda/asagida, Negatif = hedef solda/yukarida.
            dt:    Gecen sure (saniye). None ise otomatik olcum yapilir.
                   Simulasyonda sabit dt verilebilir.

        Returns:
            Kontrol cikisi (m/s veya normalize velocity).
            Deger -output_limit ile +output_limit arasindadir.
        """
        try:
            # --- Zaman farki hesaplama ---
            now = time.perf_counter()
            if dt is None:
                # dt verilmediyse otomatik olarak onceki cagri ile aradaki fark
                dt = now - self._last_time
            self._last_time = now

            # --- dt cok kucukse (ilk cagri veya ayni anda iki cagri) ---
            # Sifira bolme hatasini onlemek icin minimum dt degeri
            if dt < 1e-6:
                dt = 1e-6

            # --- Proportional (Oransal) terim ---
            # Hata ne kadar buyukse, cikis o kadar buyuk olur.
            # Ornek: hedef 10 piksel sagdaysa, p = 0.08 * 10 = 0.8
            p = self.kp * error

            # --- Integral terim ---
            # Gecmis hatalarin zamana gore toplami.
            # Kucuk ama surekli sapmalari duzeltir (ornegin ruzgar etkisi).
            # Windup korumasi: integral degeri -limit ile +limit arasinda tutulur.
            # Aksi halde uzun sureli hata birikimi asiri buyuk cikis uretir.
            self._integral += error * dt
            self._integral = max(-self.integral_limit,
                                 min(self.integral_limit, self._integral))
            i = self.ki * self._integral

            # --- Derivative (Turev) terim ---
            # Hatanin degisim hizi: (simdiki_hata - onceki_hata) / dt
            # Ani hata degisimlerinde frenleme etkisi yapar.
            # Titresimi (osilasyon) azaltir, sistemi kararlastirir.
            d = self.kd * (error - self._prev_error) / dt
            self._prev_error = error  # Sonraki frame icin sakla

            # --- Ham PID cikisi ---
            output = p + i + d

            # --- EMA (Exponential Moving Average) yumusatma ---
            # Cikis sinyalini yumusatir, ani atlamalari onler.
            # alpha = 1.0 ise tam ham PID, alpha = 0.0 ise degismez.
            # Formul: output = alpha * yeni + (1-alpha) * eski
            alpha = max(0.0, min(1.0, self.output_smoothing))
            output = alpha * output + (1.0 - alpha) * self._prev_output

            # --- Slew rate sinirlamasi ---
            # Bir frame'de cikisin ne kadar degisebilecegini sinirlar.
            # Motorlara ani yuk binmesini onler, mekanik stres azaltir.
            # max_step = slew_rate_limit * dt (saniyedeki degisim * zaman)
            if self.slew_rate_limit > 0:
                max_step = self.slew_rate_limit * dt
                output = max(self._prev_output - max_step,
                             min(self._prev_output + max_step, output))

            # --- Cikis doyum (saturation) ---
            # Cikisi -output_limit ile +output_limit arasinda tutar.
            # Drone'a asiri yuksek hiz komutu gitmesini engeller.
            output = max(-self.output_limit, min(self.output_limit, output))

            # --- Onceki cikisi guncelle (sonraki frame icin) ---
            self._prev_output = output
            return output
        except Exception as e:
            print(f'[HATA - PIDController.update] {e}')
            traceback.print_exc()
            return 0.0

    def reset(self) -> None:
        """
        Hedef kaybi, hover veya mod degisiminde PID hafizasini sifirlar.

        Bu fonksiyon su durumlarda cagrilir:
        - Hedef tamamen kayboldu ve yeni hedef aranacak
        - Operator SPACE tusuna bastı (hover modu)
        - Gorev durumu degisti (TRACKING -> CENTERING gecisi)
        - Acil durum tetiklendi

        Sifirlama yapilmazsa:
        - Eski integral degeri yeni hedefe yanlis komut uretir
        - Onceki hata turev hesabini bozar
        - Onceki cikis yumusatmayi yaniltir
        """
        try:
            self._integral = 0.0           # Birikmis hatayi sifirla
            self._prev_error = 0.0         # Onceki hatayi sifirla
            self._prev_output = 0.0        # Onceki cikisi sifirla
            self._last_time = time.perf_counter()  # Zaman referansini guncelle
        except Exception as e:
            print(f'[HATA - PIDController.reset] {e}')
            traceback.print_exc()


# =============================================================================
# Cift Eksen PID Kontrolcu
# =============================================================================
# Drone hedef takibinde x (yatay) ve y (dikey) eksenlerinde ayri ayri
# PID kontrolu gerekir. Bu sinif iki PIDController'i sarmalar.
# x ekseni: goruntudeki yatay sapma -> drone sag/sol hareketi
# y ekseni: goruntudeki dikey sapma -> drone ileri/geri hareketi
# =============================================================================
class DualAxisPID:
    """
    x ve y ekseni icin iki PIDController sarar.
    Drone velocity komutlarini dogrudan uretir.

    Neden iki ayri PID?
    - Drone'un yatay ve dikey hareketleri bagimsizdir
    - Her eksenin kendi hata, integral ve turev hesabi vardir
    - x hatasina gore vy (sag/sol hiz) uretilir
    - y hatasina gore vx (ileri/geri hiz) uretilir
    """

    def __init__(
        self,
        kp: float = 0.08,
        ki: float = 0.005,
        kd: float = 0.03,
        output_limit: float = 2.0,
        output_smoothing: float = 0.35,
        slew_rate_limit: float = 1.0,
    ):
        """
        Yatay ve dikey merkezleme icin iki PID kontrolcu olusturur.

        Ayni parametreler her iki eksene de uygulanir.
        Farkli kazanclar istenirse self.x ve self.y uzerinden
        dogrudan erisim mumkundur:
            pid.x.kp = 0.1   # Yatay icin farkli kp
            pid.y.kp = 0.06  # Dikey icin farkli kp
        """
        try:
            # X ekseni PID: goruntudeki yatay sapmaya gore hiz uretir
            self.x = PIDController(kp, ki, kd, output_limit,
                                   output_smoothing=output_smoothing,
                                   slew_rate_limit=slew_rate_limit)
            # Y ekseni PID: goruntudeki dikey sapmaya gore hiz uretir
            self.y = PIDController(kp, ki, kd, output_limit,
                                   output_smoothing=output_smoothing,
                                   slew_rate_limit=slew_rate_limit)
        except Exception as e:
            print(f'[HATA - DualAxisPID.__init__] {e}')
            traceback.print_exc()
            raise

    def update(self, error_x: float, error_y: float, dt: float = None):
        """
        X/Y merkez hatalarindan iki eksenli hiz komutu uretir.

        Bu fonksiyon her frame'de bir kez cagrilir.

        Args:
            error_x: Yatay sapma (-1.0 sol, +1.0 sag)
            error_y: Dikey sapma (-1.0 yukari, +1.0 asagi)
            dt: Gecen sure (saniye). Her iki eksende de ayni dt kullanilir.

        Returns:
            (vx, vy): Normalize velocity komutu (-output_limit .. +output_limit)
            Not: Bu degerler main.py'de kamera->drone koordinat donusumunden gecer.
        """
        try:
            # X ekseni PID guncelle -> yatay hiz komutu
            vx = self.x.update(error_x, dt)
            # Y ekseni PID guncelle -> dikey hiz komutu
            vy = self.y.update(error_y, dt)
            return vx, vy
        except Exception as e:
            print(f'[HATA - DualAxisPID.update] {e}')
            traceback.print_exc()
            return 0.0, 0.0

    def reset(self) -> None:
        """
        Iki eksendeki PID hafizasini birlikte sifirlar.

        Her iki eksenin integral, turev ve onceki cikis degerleri
        ayni anda sifirlanir. Tutarsiz durum olusmasini onler.
        """
        try:
            self.x.reset()
            self.y.reset()
        except Exception as e:
            print(f'[HATA - DualAxisPID.reset] {e}')
            traceback.print_exc()
