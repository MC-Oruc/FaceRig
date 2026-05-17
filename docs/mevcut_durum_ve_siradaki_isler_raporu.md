# Mevcut Durum ve Siradaki Isler Raporu

Tarih: 2026-05-17

## Ozet

GRU tabanli mimariye gecildi. Egitim artik ara checkpoint uretiyor ve UI uzerinden secilen checkpoint'ten devam edebiliyor. Son egitim 600 epoch hedefiyle basladi, 428. epoch'ta `overfit_gap` nedeniyle durdu.

Son model belirgin sekilde iyilesti, fakat hedef kaliteye tam ulasmadi. Artik daha fazla epoch tek basina ana cozum gibi gorunmuyor. Siradaki isler veri, validasyon, resume schedule ve genelleme tarafinda.

## Mevcut Teknik Durum

- Model tipi: `FaceRigGRU`
- Hidden size: `64`
- Input size: `35`
- Output size: `24`
- Max step: `0.05`
- Reference dt: `0.05`
- Warmup steps: `10`
- Training device: `cuda`
- Checkpoint sistemi: aktif
- UI resume secimi: aktif
- Auto stop tetikleyicileri: ayri ayri acilip kapatilabiliyor

## Son Egitim Sonucu

| Alan | Deger |
|---|---:|
| Hedef epoch | 600 |
| Tamamlanan epoch | 428 |
| Stop reason | `overfit_gap` |
| Train window | 2076 |
| Validation window | 231 |
| Best val loss | `0.002163748` |
| Final val loss | `0.002177663` |
| Target val loss | `0.002000` |
| Final train loss | `0.000179510` |
| Final gap ratio | `12.13x` |
| Best epoch | 421 |

400. epoch ile karsilastirma:

| Epoch | Val loss |
|---:|---:|
| 400 | `0.002198796` |
| 421 | `0.002163748` |
| 428 | `0.002177663` |

Yorum: 400'den sonra kucuk bir iyilesme var, fakat kazanc azaldi. 421 civari en iyi nokta gorunuyor.

## Loss Component Durumu

Final validation componentleri:

| Component | Deger |
|---|---:|
| pose_loss | `0.001809204` |
| delta_loss | `0.001809204` |
| velocity_loss | `0.000078329` |
| jerk_loss | `0.000134776` |
| range_loss | `0.000000676` |

Yorum:

- Ana sorun `pose_loss` ve `delta_loss`.
- Velocity, jerk ve range taraflari ana problem degil.
- Model yuz durumunu tahmin ederken validation tarafinda halen zorlanıyor.

## Checkpoint Durumu

Son run:

```text
run_id: run_20260517-170824_538035929b
last checkpoint: models/training_checkpoints/run_20260517-170824_538035929b/epoch_0428.pt
resume source: models/training_checkpoints/run_20260517-170824_538035929b/epoch_0400.pt
```

Checkpoint sistemi calisiyor. Manifest icinde epoch bazli kayitlar gorunuyor. Resume kontrolunde dataset/model/egitim imzasi korunuyor; auto-stop kurallari imzadan cikarildi, cunku uyumlulugu bozmuyor.

## Bilinen Sorunlar

1. Resume sonrasi teacher forcing schedule zipladi.

400. epoch'ta teacher forcing ratio `0.4` idi. 600 epoch hedefiyle resume edilince 410. epoch civarinda ratio tekrar `0.66` seviyesine cikti. Bu istenen bir davranis degil. Resume egitimi ayni schedule fazindan devam etmeli.

2. Validation gap yuksek.

```text
train loss: 0.000179510
val loss:   0.002177663
gap:        12.13x
```

Bu genelleme probleminin ana isareti.

3. Validation split pencere bazli olabilir.

Eger ayni sequence'tan tureyen pencereler hem train hem validation'a dusuyorsa olcum temiz degil. Sequence bazli validation ayrimi daha dogru olur.

4. Sentetik veri gercek kullanim araligini tam kapsamiyor.

Mevcut sentetik ayarlar:

```text
sequence_max_frames: 600
emotion_gap_max_seconds: 20
```

Gercek kullanimda iki duygu guncellemesi arasinin cogunlukla 1 dakikadan az, ust sinirda 2 dakikaya yakin olabilecegi soylenmisti. Bu nedenle mevcut veri uzun bosluk davranisini yeterince temsil etmiyor.

5. Sequence window kisa.

```text
sequence_window: 128
30 FPS icin yaklasik 4.27 saniye
```

Bu, uzun sureli durum tasima davranisini egitmek icin zayif kalabilir.

## Yapilmasi Gerekenler

Oncelik sirasi:

1. Resume teacher forcing schedule duzelt.

Resume sonrasi schedule geri ziplamamali. Checkpoint icinde schedule state veya baslangic epoch mantigi tutulmali.

2. Validation ayrimini sequence bazli yap.

Train ve validation pencereleri ayni sequence kokunden gelmemeli. Bu, genelleme olcumunu daha guvenilir yapar.

3. Sentetik veri zaman araligini gercek senaryoya yaklastir.

`emotion_gap_max_seconds` 20 saniyeden daha yukariya alinmali. 60-120 saniye araligi icin ayri uzun sekans seti dusunulmeli.

4. Uzun rollout egitim/evaluation ekle.

Sadece 128 timestep window yeterli degil. En azindan ayri bir uzun rollout validation testi olmali.

5. Pose/delta hatasina odaklan.

Loss componentleri ana sorunun pose/delta oldugunu gosteriyor. Bir sonraki denemede veri cesitliligi, hedef hareket dagilimi ve pose/delta loss davranisi incelenmeli.

6. Auto-stop kurallarini koru ama deney bazli kullan.

Varsayilan onerilen durum:

```text
Stop Val Target: acik
Stop Train Target: kapali
Stop Divergence: acik
Stop Plateau: acik
Stop Overfit: acik
```

`Stop Train Target` sadece kontrollu kisa deneylerde acilmali.

7. Holdout evaluation ekle.

Egitimde kullanilmayan ayri bir sentetik veya gercek veri dosyasi ile final model ayrica test edilmeli.

## Simdilik Daha Fazla Epoch?

Tek basina daha fazla epoch birinci oncelik degil.

428. epoch'ta stop mantikli:

```text
best val: 0.002164
target:   0.002000
gap:      12.13x
```

Hedefe cok yakin, ama genelleme acigi buyuk. Bu noktadan sonra ana kazanc epoch sayisindan cok veri/validasyon/schedule duzeltmelerinden beklenmeli.

## Kisa Sonuc

Model calisiyor ve ilerleme var. Checkpoint/resume sistemi artik maliyetli egitim icin gerekli altyapiyi sagliyor. Ancak mevcut kalite siniri buyuk olasilikla epoch eksiginden degil; veri kapsami, validasyon ayrimi, uzun baglam egitimi ve resume schedule davranisindan geliyor.
