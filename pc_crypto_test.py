"""
pc_crypto_test.py
-----------------
Donanimsiz AES-128 CTR Sifreleme Simulasyonu

Bu dosya, crypto_bridge.py'nin sifreleme/cozme islevini
DONANIMSIZ olarak (Holybro RF modulu olmadan) PC'de test eder.

Ne yapar?
  1. Ornek bir MAVLink komutu olusturur (ham metin)
  2. AES-128 CTR ile sifreler (havaya basilacak hali)
  3. Sifreli veriyi cozer (yer istasyonunda cozulmus hali)
  4. Orijinal ile cozulmusu karsilastirir (veri butunlugu kontrolu)

Ne zaman kullanilir?
  - Sifreleme algoritmasi degistirildiginde (CTR -> GCM vb.)
  - Anahtar veya IV degistirildiginde
  - cryptography kutuphanesi guncellendikten sonra
  - Takim uyelerine sifreleme akisini gostermek icin

OLMAZSA OLMAZ:
  - Orijinal veri ile cozulmus veri BIREBIR AYNI olmali
  - Esit degilse anahtar/IV uyumsuzlugu var demektir
  - Bu test basarisiz olursa gercek ucusta veri bozulur

Bagimlilklar:
  pip install cryptography
"""

import traceback
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

# --- Sifreleme Ayarlari ---
# Bu degerler crypto_bridge.py ile AYNI olmalidir.
# Farkli olursa sifreleme/cozme uyumsuzlugu olusur.
SECRET_KEY = b'Teknofest2026Key'  # 16 Byte (128 bit) gizli anahtar
IV = b'1234567890123456'          # 16 Byte baslangic vektoru (nonce)


def encrypt_data(data):
    """
    Veriyi AES-128 CTR modu ile sifreler.

    Args:
        data: Sifrelenmemis ham veri (bytes)

    Returns:
        Sifreli veri (bytes)
    """
    try:
        # AES-128 CTR cipher olustur
        cipher = Cipher(algorithms.AES(SECRET_KEY), modes.CTR(IV), backend=default_backend())
        encryptor = cipher.encryptor()
        return encryptor.update(data)
    except Exception as e:
        print(f'[HATA - pc_crypto_test.encrypt_data] {e}')
        traceback.print_exc()
        raise


def decrypt_data(data):
    """
    Sifreli veriyi cozerek orijinal haline dondurur.

    Args:
        data: Sifreli veri (bytes)

    Returns:
        Cozulmus orijinal veri (bytes)
    """
    try:
        # AES-128 CTR cipher olustur (ayni anahtar ve IV)
        cipher = Cipher(algorithms.AES(SECRET_KEY), modes.CTR(IV), backend=default_backend())
        decryptor = cipher.decryptor()
        return decryptor.update(data)
    except Exception as e:
        print(f'[HATA - pc_crypto_test.decrypt_data] {e}')
        traceback.print_exc()
        raise


if __name__ == "__main__":
    try:
        print("--- Teknofest Uctan Uca Sifreleme Testi ---\n")

        # ─────────────────────────────────────────────────────────────────
        # 1. Asama: Ornek MAVLink komutu olustur
        # ─────────────────────────────────────────────────────────────────
        # Bu, mission_controller.py'den gelen gercek bir velocity
        # komutunu simule eder. Gercekte binary MAVLink paketi olur
        # ama test icin okunabilir metin kullaniyoruz.
        orijinal_veri = b"MAVLINK_KOMUTU: V_x=1.5, V_y=0.0, V_z=-2.0"
        print(f"1. IHA'nin Urettigi Orijinal Veri: {orijinal_veri}")
        print(f"   Orijinal Veri Boyutu: {len(orijinal_veri)} byte\n")

        # ─────────────────────────────────────────────────────────────────
        # 2. Asama: Sifreleme (drone tarafinda, havaya cikmadan once)
        # ─────────────────────────────────────────────────────────────────
        # Bu islem crypto_bridge.py'nin udp_to_serial() fonksiyonunda yapilir.
        # Sifreli veri RF modulu uzerinden havaya basilir.
        # Rakip takim RF sinyalini dinlese bile sadece anlamsiz baytlar gorur.
        sifreli_veri = encrypt_data(orijinal_veri)
        print(f"2. Havaya Basilan Sifreli Veri: {sifreli_veri}")
        print(f"   (Eger bir takim sizi dinlerse sadece bu anlamsiz baytlari gorur)\n")

        # ─────────────────────────────────────────────────────────────────
        # 3. Asama: Sifre Cozme (yer istasyonu tarafinda, RF'den alindiktan sonra)
        # ─────────────────────────────────────────────────────────────────
        # Bu islem crypto_bridge.py'nin serial_to_udp() fonksiyonunda yapilir.
        # Cozulmus MAVLink paketi QGC veya Mission Planner'a UDP ile iletilir.
        cozulmus_veri = decrypt_data(sifreli_veri)
        print(f"3. Yer Istasyonunda Cozulen Veri: {cozulmus_veri}\n")

        # ─────────────────────────────────────────────────────────────────
        # 4. Sonuc Kontrolu: Veri butunlugu dogrulamasi
        # ─────────────────────────────────────────────────────────────────
        # OLMAZSA OLMAZ: Orijinal ve cozulmus veri BIREBIR AYNI olmali.
        # Esit degilse sifreleme algoritmasi, anahtar veya IV'de sorun var.
        # Bu durumda gercek ucusta MAVLink komutlari bozulur ve
        # drone yanlis komutlar alir - COK TEHLIKELI!
        if orijinal_veri == cozulmus_veri:
            print("SONUC: BASARILI! Veri sifrelendi, havadan aktarildi "
                  "(simule edildi) ve kayipsiz cozuldu.")
        else:
            print("SONUC: HATA! Veri cozulurken bozuldu. "
                  "Anahtar veya IV uyumsuzlugu olabilir!")
    except Exception as e:
        print(f'[HATA - pc_crypto_test.__main__] {e}')
        traceback.print_exc()