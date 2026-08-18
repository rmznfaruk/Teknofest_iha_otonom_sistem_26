# Teknofest İHA/Drone Otonom Uçuş ve Görüntü İşleme Sistemi

Bu proje, Teknofest İnsansız Hava Araçları yarışması kapsamında geliştirilmiş otonom uçuş, hedef tespiti ve takip sistemlerinin kaynak kodlarını içermektedir.

## Özellikler

*   **Otonom Uçuş Kontrolü:** İHA'nın görev planına göre otonom olarak hareket etmesini sağlayan uçuş kontrolcüsü (`iha_controller.py`, `mission_controller.py`).
*   **Görüntü İşleme ve Hedef Tespiti:** Ultralytics YOLOv8 tabanlı hedef tespit algoritmaları. Özel eğitilmiş modeller (`drone_plaka_best.pt`, `iha_levha_best.pt`) ile plaka/levha ve diğer araçların tespiti (`detector.py`).
*   **Hedef Takibi:** Tespit edilen hedeflerin görüntü üzerinde takibi (`tracker.py`) ve PID kontrolcüsü (`pid_controller.py`) ile hedefe yönelim.
*   **Arayüz:** Sistem durumunu, kamera görüntüsünü ve uçuş verilerini anlık olarak gösteren kullanıcı arayüzü (`arayuz.py`).
*   **Kriptolu Haberleşme:** Veri güvenliğini sağlamak amacıyla oluşturulmuş kriptolu haberleşme modülü (`crypto_bridge.py`).
*   **Görev Yönetimi:** Tarama ve tespit görevleri için özel algoritmalar (`tarama_tespit_mesafe.py`, `target_selector.py`).

## Kurulum ve Gereksinimler

Projeyi çalıştırmak için gerekli Python kütüphaneleri `requirements.txt` dosyasında listelenmiştir. Kurulum için aşağıdaki komutu kullanabilirsiniz:

```bash
pip install -r requirements.txt
```

## Yapılandırma

Sistem ayarları (bağlantı portları, kamera ayarları, model yolları vb.) `config.yaml` dosyası üzerinden yapılmaktadır. Uçuş öncesi bu dosyanın kendi donanımınıza uygun şekilde güncellenmesi gerekmektedir.

## Kullanım

Ana sistemi başlatmak için:

```bash
python main.py
```
veya
```bash
python drone_main.py
```

## Notlar
Bu repo, Teknofest yarışma süreci boyunca geliştirilmiş olan algoritma ve kod mimarisini sergilemek amacıyla paylaşılmıştır.
