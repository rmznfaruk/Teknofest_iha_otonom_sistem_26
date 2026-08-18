"""
crypto_bridge.py
----------------
Teknofest 2026 - Uctan Uca Sifreleme Koprusu (AES-128 CTR)

Bu dosya, drone (RPi) ile yer istasyonu (PC) arasindaki MAVLink
haberlesme verisini AES-128 CTR moduyla sifreler.

Neden sifreleme gerekli?
  - Yarismada rakip takimlar RF sinyallerini dinleyebilir
  - Sifrelenmemis MAVLink paketleri acik metin olarak havadan gider
  - AES-128 CTR ile veri sifrelenerek Holybro RF modulune gonderilir
  - Diger ucta ayni anahtar ile cozulur

Calisma mantigi:
  1. Otonomi yazilimi (mission_controller.py) MAVLink paketini UDP ile gonderir
  2. Bu kopru UDP'den alinan paketi AES ile sifreler
  3. Sifreli veri seri port (Holybro RF modulu) uzerinden havaya basilir
  4. Yer istasyonundaki kopru, RF'den gelen sifreli veriyi cozer
  5. Cozulmus MAVLink paketi Mission Planner / QGC'ye UDP ile iletilir

OLMAZSA OLMAZ:
  - SECRET_KEY ve IV her iki ucta (drone + yer istasyonu) AYNI olmali
  - Anahtar degistirilirse her iki tarafta da degistirilmeli
  - IV (Initialization Vector) her oturumda farkli olmali (gercek uretimde)
  - Seri port acilamazsa program hata vererek durur (guvensiz iletisim onlenir)

Bagimlilklar:
  pip install cryptography pyserial
"""

import socket
import threading
import traceback
import serial
import sys
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

# --- GUVENLIK AYARLARI ---
# AES-128 icin 16 byte (128 bit) anahtar gereklidir.
# Bu anahtar hem drone'da hem yer istasyonunda AYNI olmalidir.
# DIKKAT: Gercek uretimde bu anahtari kodda sabit tutmayin,
# guvenli bir dosyadan veya ortam degiskeninden okuyun.
SECRET_KEY = b'Teknofest2026RYS'  # 16 Byte gizli anahtar

# IV (Initialization Vector): Sifreleme baslangic vektoru.
# CTR modunda nonce olarak kullanilir.
# DIKKAT: Gercek uretimde her oturum icin rastgele IV uretilmeli
# ve paket basligi ile birlikte gonderilmelidir.
IV = b'1234567890123456'          # 16 Byte baslangic vektoru


def encrypt_data(data):
    """
    Veriyi AES-128 CTR modu ile sifreler.

    CTR (Counter) modu neden secildi?
    - Stream cipher gibi calisir, herhangi bir boyuttaki veriyi sifreler
    - Padding gerektirmez (MAVLink paketleri degisken boyutludur)
    - Paralel islenebilir (hizli)

    OLMAZSA OLMAZ: Ayni anahtar ve IV ile sifrelenen veri,
    yalnizca ayni anahtar ve IV ile cozulebilir.

    Args:
        data: Sifrelenmemis ham veri (bytes)

    Returns:
        Sifreli veri (bytes) - ayni uzunlukta
    """
    try:
        # AES-128 CTR cipher nesnesi olustur
        cipher = Cipher(algorithms.AES(SECRET_KEY), modes.CTR(IV), backend=default_backend())
        # Sifreleme nesnesi al
        encryptor = cipher.encryptor()
        # Veriyi sifrele ve dondur (finalize() ek blok uretmez, CTR'da gereksiz)
        return encryptor.update(data)
    except Exception as e:
        print(f'[HATA - crypto_bridge.encrypt_data] {e}')
        traceback.print_exc()
        raise


def decrypt_data(data):
    """
    Sifreli veriyi cozerek orijinal MAVLink formatina cevirir.

    CTR modunda sifreleme ve cozme ayni islemdir (XOR tabanli).
    Ancak API tutarliligi icin ayri fonksiyon kullanilir.

    Args:
        data: Sifreli veri (bytes)

    Returns:
        Cozulmus orijinal veri (bytes)
    """
    try:
        # AES-128 CTR cipher nesnesi olustur (ayni anahtar ve IV)
        cipher = Cipher(algorithms.AES(SECRET_KEY), modes.CTR(IV), backend=default_backend())
        # Cozme nesnesi al
        decryptor = cipher.decryptor()
        # Sifreyi coz ve orijinal veriyi dondur
        return decryptor.update(data)
    except Exception as e:
        print(f'[HATA - crypto_bridge.decrypt_data] {e}')
        traceback.print_exc()
        raise


def udp_to_serial(sock, ser):
    """
    Otonomi yazilimindan (UDP) gelen sifresiz MAVLink verisini alir,
    AES ile sifreler ve Holybro RF modulune (Serial) gonderir.

    Bu fonksiyon ayri bir thread'de calisir.
    Drone tarafinda calisir: mission_controller -> UDP -> bu fonksiyon -> RF

    OLMAZSA OLMAZ:
    - UDP'den veri gelmezse (recvfrom bloklayici) thread bekler
    - Seri port kapanirsa (kablo cikarsa) hata yakalanir ve dongu biter
    - Sifreli veri tam olarak seri porta yazilir (write bloklayici)

    Args:
        sock: UDP soket nesnesi (dinleme)
        ser: Seri port nesnesi (Holybro RF)
    """
    while True:
        try:
            # UDP'den MAVLink paketi al (max 2048 byte)
            # recvfrom: veri gelene kadar bekler (bloklayici)
            data, addr = sock.recvfrom(2048)
            if data:
                # Gelen veriyi AES ile sifrele
                encrypted_data = encrypt_data(data)
                # Sifreli veriyi RF modulune gonder
                ser.write(encrypted_data)
        except Exception as e:
            # Seri port hatasi, soket kapanmasi vb.
            print(f"[HATA - crypto_bridge.udp_to_serial] {e}")
            traceback.print_exc()
            break


def serial_to_udp(sock, ser, target_udp_ip, target_udp_port):
    """
    Holybro RF'den (Serial) gelen sifreli veriyi alir,
    AES ile cozer ve sisteme (UDP) gonderir.

    Bu fonksiyon ayri bir thread'de calisir.
    Yer istasyonu tarafinda calisir: RF -> bu fonksiyon -> UDP -> QGC

    OLMAZSA OLMAZ:
    - Seri port buffer'i bos olabilir (in_waiting = 0), bu durumda bekle
    - Cozulmus veri bozuksa (yanlis anahtar) QGC hata verir
    - Thread daemon modunda calisir, ana program kapaninca otomatik durur

    Args:
        sock: UDP soket nesnesi (gonderme)
        ser: Seri port nesnesi (Holybro RF)
        target_udp_ip: Hedef UDP IP adresi
        target_udp_port: Hedef UDP port numarasi
    """
    while True:
        try:
            # Seri port buffer'inda veri var mi kontrol et
            if ser.in_waiting > 0:
                # Buffer'daki tum veriyi oku
                encrypted_data = ser.read(ser.in_waiting)
                # AES ile sifreyi coz
                decrypted_data = decrypt_data(encrypted_data)
                # Cozulmus MAVLink verisini UDP ile QGC/Mission Planner'a gonder
                sock.sendto(decrypted_data, (target_udp_ip, target_udp_port))
        except Exception as e:
            # Seri port veya soket hatasi
            print(f"[HATA - crypto_bridge.serial_to_udp] {e}")
            traceback.print_exc()
            break


def start_bridge(serial_port, baud_rate, udp_ip, udp_listen_port, udp_target_port):
    """
    Kripto koprusunu baslatir: seri port ve UDP baglantisini kurar,
    iki yonlu iletisim thread'lerini baslatir.

    Calisma sirasi:
    1. Seri portu ac (Holybro RF modulu)
    2. UDP soketini bagla (otonomi yazilimi dinleme)
    3. UDP -> Serial thread'ini baslat (sifreleme yonu)
    4. Serial -> UDP thread'ini baslat (cozme yonu)
    5. Ctrl+C ile kapatilana kadar calis

    OLMAZSA OLMAZ:
    - Seri port acilamazsa (kablo yok, yanlis port) program durur
    - Her iki thread da daemon modunda calisir
    - Ctrl+C ile temiz kapatma yapilir (soket + seri port kapatilir)

    Args:
        serial_port: RF modulu seri port adresi (ornek: COM5, /dev/ttyUSB0)
        baud_rate: Seri haberlesme hizi (ornek: 115200)
        udp_ip: Yerel IP adresi (genelde 127.0.0.1)
        udp_listen_port: Otonomi yaziliminin veri gonderdigi port
        udp_target_port: QGC/Mission Planner'in dinledigi port
    """
    try:
        print("\n--- RYS Kripto Koprusu Aktif ---")
        print(f"[*] Donanim (RF) Portu: {serial_port} @ {baud_rate}")
        print(f"[*] Dinlenen Yerel Port: {udp_ip}:{udp_listen_port}")
        print(f"[*] Hedef Yerel Port: {udp_ip}:{udp_target_port}")

        # --- Seri port baglantisi ---
        # Holybro RF modulu USB uzerinden seri port olarak gorunur
        # Acilamazsa program hata ile durur (guvensiz iletisim onlenir)
        try:
            ser = serial.Serial(serial_port, baud_rate, timeout=0.1)
        except Exception as e:
            print(f"\n[HATA - crypto_bridge.start_bridge] Seri port ({serial_port}) acilamadi: {e}")
            traceback.print_exc()
            print("Eger PC'de donanimsiz test yapiyorsaniz bu hata normaldir.")
            print("Donanim testi icin pc_crypto_test.py kullanin.")
            sys.exit(1)

        # --- UDP soket ayari ---
        # Otonomi yazilimindan gelen MAVLink paketlerini dinler
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((udp_ip, udp_listen_port))

        # --- Iki yonlu iletisim thread'leri ---
        # Thread 1: UDP'den al -> sifrele -> seri porta yaz
        t1 = threading.Thread(target=udp_to_serial, args=(sock, ser), daemon=True)
        # Thread 2: Seri porttan al -> coz -> UDP'ye yaz
        t2 = threading.Thread(target=serial_to_udp, args=(sock, ser, udp_ip, udp_target_port), daemon=True)

        t1.start()
        t2.start()

        # Ana thread: Ctrl+C bekle
        try:
            t1.join()
            t2.join()
        except KeyboardInterrupt:
            print("\nKopru manuel olarak kapatildi.")
            ser.close()   # Seri portu kapat
            sock.close()  # UDP soketini kapat
    except SystemExit:
        raise
    except Exception as e:
        print(f'[HATA - crypto_bridge.start_bridge] {e}')
        traceback.print_exc()
        raise


if __name__ == "__main__":
    # ==========================================================================
    # RPi ve Yer Istasyonu Ayarlari
    # ==========================================================================
    # Gercek donanima baglandiginda asagidaki degerleri guncellemeniz gerekir:
    # - PORT: Holybro RF modulunun seri port adresi
    #   Linux: "/dev/ttyUSB0" veya "/dev/ttyACM0"
    #   Windows: "COM5" veya baska COM numarasi
    # - BAUD: Holybro'nun haberlesme hizi (genelde 115200 veya 57600)
    # - LISTEN_PORT: mission_controller.py'nin veri gonderdigi port
    # - TARGET_PORT: QGC veya Mission Planner'in dinledigi port
    # ==========================================================================
    PORT = "COM5"
    BAUD = 115200

    LOCAL_IP = "127.0.0.1"
    LISTEN_PORT = 14551  # Otonomi yazilimindan gelen veriyi dinledigi port
    TARGET_PORT = 14550  # Mission Planner/QGC'ye cozulmus veriyi atacagi port

    start_bridge(PORT, BAUD, LOCAL_IP, LISTEN_PORT, TARGET_PORT)