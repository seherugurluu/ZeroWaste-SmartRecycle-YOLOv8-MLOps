# ZeroWaste SmartRecycle CNN MLOps

Altı sınıflı atık görüntüsü sınıflandırma sistemi. Proje, hazır ImageNet ağırlıklarıyla başlatılan ResNet50 CNN modelini atık veri setine göre fine-tune eder ve MLOps uygulamalarını korur.

## Sınıflar

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Veri seti

Kullanılan veri seti, 2.527 görselden oluşan klasör tabanlı `TrashType_Image_Dataset` veri setidir. Ham veri `data_classification/raw/TrashType_Image_Dataset` altında, eğitim için oluşturulan splitler ise şu yapıda tutulur:

```text
data_classification/split/
├── train/<class_name>/
├── valid/<class_name>/
└── test/<class_name>/
```

Ham veri setini çıkardıktan sonra splitleri oluşturun:

```powershell
poetry run python src/prepare_dataset.py `
  --input data_classification/raw/TrashType_Image_Dataset `
  --output data_classification/split
```

Veri setini doğrulama:

```powershell
poetry run python src/validate_dataset.py
poetry run pytest -q
```

## Kurulum

```powershell
poetry install
```

CUDA kullanılabilir durumdaysa config içindeki `device: cuda` ayarı GPU kullanır; GPU yoksa eğitim otomatik olarak CPU'ya düşer.

## Eğitim

`configs/train.yaml` içindeki ayarlarla ResNet50 transfer learning eğitimi başlatılır:

```powershell
poetry run python src/train.py --config configs/train.yaml
```

En iyi model şu konuma kaydedilir:

```text
models/cnn/best_model.pth
```

Veri setindeki `trash` sınıfı diğer sınıflardan daha az örneğe sahip olduğu için eğitimde weighted sampler ve görüntü artırma kullanılır.

## Değerlendirme

```powershell
poetry run python src/evaluate.py --config configs/train.yaml
```

Değerlendirme sonucu `reports/cnn/metrics.json` ve `reports/cnn/evaluation_report.md` içine yazılır. Raporda accuracy, macro F1, sınıf bazlı precision/recall/F1 ve confusion matrix bulunur. Nesne tespiti için kullanılan mAP metriği bu CNN sınıflandırma akışında kullanılmaz.

## MLOps

- Veri doğrulama: `src/validate_dataset.py`
- Deterministik veri bölme: `src/prepare_dataset.py`
- Model eğitimi: `src/train.py`
- Model değerlendirme: `src/evaluate.py`
- Otomatik testler: `tests/`
- Veri sürümleme: DVC yapılandırması
- CI/CD: `.github/workflows/`
- Docker doğrulama: `docker-compose.yml`

CNN ham veri seti DVC ile `data_classification/raw.dvc` üzerinden izlenir. `data_classification/split` klasörü, `src/prepare_dataset.py` ile yeniden üretildiği için Git'e alınmaz. Docker dataset'i image içine kopyalamaz; `docker-compose.yml` üzerinden salt-okunur volume olarak bağlar.

DVC remote'un ortak adı Git'e yazılır; kişisel OneDrive yolu ise her bilgisayarda yerel olarak tanımlanır. Ortak `ZeroWaste-DVC-Remote` klasörünü OneDrive'da ekip üyeleriyle paylaşın ve kendi bilgisayarınızdaki yolu kullanın:

```powershell
poetry run dvc remote modify --local shared-onedrive url "C:\Users\<kullanici>\OneDrive\ZeroWaste-DVC-Remote"
poetry run dvc pull data_classification/raw.dvc
```

Her ekip üyesi kendi OneDrive kullanıcı klasörünü yazmalıdır; bu kişisel yol Git'e gönderilmez.

Ardından veri splitlerini oluşturup doğrulayın:

```powershell
poetry run python src/prepare_dataset.py `
  --input data_classification/raw/TrashType_Image_Dataset `
  --output data_classification/split
poetry run dvc status
poetry run pytest -q
```

## Eski YOLOv8 çıktıları

CNN dönüşümü aktif eğitim ve değerlendirme akışından YOLOv8 bağımlılığını kaldırır. Eski YOLO veri seti ve deney çıktıları geri dönüş amacıyla workspace'te tutulabilir; yeni CNN kodu bunlara başvurmaz.

Bu eski dosyalar güvenli geçiş için şimdilik silinmemiştir. Aktif üretim modeli yalnızca `models/cnn/best_model.pth` dosyasıdır. YOLO dosyaları daha sonra ayrı bir arşiv branch'ine alındıktan sonra kaldırılabilir.

## Takım

- Seher Uğurlu
- Damla Su Özbek
- Merve Maguz

**Ders:** MLOps

## FastAPI arayüzü

Eğitilmiş CNN modeliyle görsel yükleyip atık sınıfı tahmini almak için:

```powershell
poetry install
poetry run uvicorn app.main:app --reload
```

Arayüz `http://127.0.0.1:8000` adresinde açılır. API uçları:

- `GET /api/health` — model ve çalışma cihazı durumu
- `GET /api/metrics` — son değerlendirme metrikleri
- `POST /api/predict` — `file` alanında görsel yükleyerek top-3 tahmin ve kutu yönlendirmesi

Sonuç ekranında atığın önerilen kutu rengi gösterilir ve **Başka fotoğraf yükle** butonuyla yeni görsel seçilebilir. Kutu renkleri yerel belediye uygulamalarına göre değişebileceğinden, uygulamadaki renk önerisini bulunduğunuz yerdeki kutu etiketleriyle karşılaştırın.

Model yolu varsayılan olarak `models/cnn/best_model.pth` konumudur. Farklı model için:

```powershell
$env:MODEL_PATH = "C:\path\model.pth"
```

### Model dosyasını GitHub'a ekleme

CNN model dosyası büyük olduğu için Git LFS ile izlenir. Git LFS kurulu bir makinede, ilk GitHub push'undan önce:

```powershell
git lfs install
git add .gitattributes .gitignore models/cnn/best_model.pth
git commit -m "Track CNN model with Git LFS"
git push origin cnn-classification
```

Model GitHub'a gönderilmeden Render/Docker build'i çalışmaz; çünkü image modeli `models/cnn/best_model.pth` yolundan kopyalar.

VS Code ile proje klasörü açıldığında API’yi otomatik başlatan görev `.vscode/tasks.json` içinde tanımlıdır. VS Code ilk kullanımda otomatik görev izni isterse **Allow and Run** seçilmelidir. Bu görev çalışırken `http://127.0.0.1:8000` adresi kullanılabilir.

## Docker ile çalıştırma

Başka bilgisayarda Python ve Poetry kurmadan çalıştırmak için yalnızca Docker Desktop gerekir:

```powershell
docker compose up --build api
```

Arayüz `http://127.0.0.1:8000` adresinde açılır. Image; FastAPI uygulamasını, CNN modelini ve gerekli runtime bağımlılıklarını içerir.

Servisi durdurmak için:

```powershell
docker compose down
```

## Render ile kalıcı yayınlama

Projede bulunan `render.yaml` dosyası, GitHub reposundan Docker tabanlı web servisi oluşturmak için hazırlanmıştır:

1. Projeyi GitHub’a push edin.
2. Render panelinde GitHub hesabını bağlayıp **New Blueprint** seçin.
3. Bu repoyu seçin ve `render.yaml` yapılandırmasını onaylayın.
4. Deploy tamamlanınca Render’ın verdiği `https://...onrender.com` adresini hocanızla paylaşın.

Render servisi Docker image’ını oluşturur, FastAPI’yi `PORT` değişkeniyle başlatır ve `/api/health` endpoint’iyle sağlık kontrolü yapar. Model image içine dahil edildiği için hocanın bilgisayarında Python, Poetry veya Docker kurulması gerekmez.
