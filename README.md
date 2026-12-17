# ZeroWaste SmartRecycle CNN MLOps

An image classification system for six types of waste. The project fine-tunes a ResNet50 CNN initialized with ImageNet weights and provides a reproducible MLOps workflow with a FastAPI web interface.

## Classes

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Dataset

The project uses the folder-based `TrashType_Image_Dataset` dataset containing 2,527 images. Raw data is stored under `data_classification/raw/TrashType_Image_Dataset`, while the generated training splits use this structure:

```text
data_classification/split/
├── train/<class_name>/
├── valid/<class_name>/
└── test/<class_name>/
```

After obtaining the raw dataset, create the splits:

```powershell
poetry run python src/prepare_dataset.py `
  --input data_classification/raw/TrashType_Image_Dataset `
  --output data_classification/split
```

Validate the dataset:

```powershell
poetry run python src/validate_dataset.py
poetry run pytest -q
```

## Installation

```powershell
poetry install
```

If CUDA is available, setting `device: cuda` in the configuration enables GPU training. Otherwise, the training pipeline automatically falls back to CPU.

## Training

Start ResNet50 transfer learning with the settings in `configs/train.yaml`:

```powershell
poetry run python src/train.py --config configs/train.yaml
```

The best model is saved to:

```text
models/cnn/best_model.pth
```

Because the `trash` class contains fewer examples than the other classes, training uses a weighted sampler and image augmentation.

## Evaluation

```powershell
poetry run python src/evaluate.py --config configs/train.yaml
```

The evaluation outputs are written to `reports/cnn/metrics.json` and `reports/cnn/evaluation_report.md`. The report includes accuracy, macro F1, per-class precision/recall/F1, and a confusion matrix. The mAP metric used for object detection is not used in this CNN classification pipeline.

## MLOps

- Dataset validation: `src/validate_dataset.py`
- Deterministic dataset splitting: `src/prepare_dataset.py`
- Model training: `src/train.py`
- Model evaluation: `src/evaluate.py`
- Automated tests: `tests/`
- Dataset versioning: DVC
- CI/CD: `.github/workflows/`
- Containerization: `Dockerfile` and `docker-compose.yml`

The CNN raw dataset is tracked with DVC through `data_classification/raw.dvc`. The generated `data_classification/split` directory is intentionally not committed because it can be recreated with `src/prepare_dataset.py`.

The shared DVC remote name is committed to Git, while the personal OneDrive path is configured locally on each machine:

```powershell
poetry run dvc remote modify --local shared-onedrive url "C:\Users\<username>\OneDrive\ZeroWaste-DVC-Remote"
poetry run dvc pull data_classification/raw.dvc
```

Each team member must configure their own local OneDrive path; this personal path is not committed to Git.

## Model architecture

The active training, evaluation, and FastAPI inference pipelines use the ResNet50 CNN. The production model is `models/cnn/best_model.pth`; the active project has no YOLOv8 dependency.

The previous YOLOv8 models and reports are preserved for reference in the [`archive/yolov8-legacy`](https://github.com/seherugurluu/ZeroWaste-SmartRecycle-YOLOv8-MLOps/tree/archive/yolov8-legacy) branch.

## Team

- Seher Ugurlu
- Damla Su Ozbek
- Merve Maguz

**Course:** MLOps

## FastAPI web interface

Run the web interface backed by the trained CNN model:

```powershell
poetry install
poetry run uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in a browser. Available API endpoints:

- `GET /api/health` — model and runtime status
- `GET /api/metrics` — latest evaluation metrics
- `POST /api/predict` — top-3 predictions and recycling-bin guidance for an uploaded image

The result screen shows the recommended recycling-bin color and includes an **Upload another photo** button. Bin colors may vary by local municipality, so verify the recommendation against the labels in your local recycling area.

The default model path is `models/cnn/best_model.pth`. To use a different model:

```powershell
$env:MODEL_PATH = "C:\path\model.pth"
```

### Adding the model to GitHub

The CNN model is tracked with Git LFS because of its file size. On a machine with Git LFS installed:

```powershell
git lfs install
git add .gitattributes .gitignore models/cnn/best_model.pth
git commit -m "Track CNN model with Git LFS"
git push origin main
```

The model must be available in GitHub before building the Render or Docker image because the image copies it from `models/cnn/best_model.pth`.

When the project folder is opened in VS Code, `.vscode/tasks.json` can start the API automatically. If VS Code asks for permission to run automatic tasks, choose **Allow and Run**.

## Docker

Docker Desktop is enough to run the project without installing Python or Poetry:

```powershell
docker compose up --build api
```

Open `http://127.0.0.1:8000` in a browser. The image includes the FastAPI application, the CNN model, and the CPU-only runtime dependencies.

Stop the service:

```powershell
docker compose down
```

## Render deployment

The `render.yaml` file defines a Docker-based web service for deployment from GitHub:

1. Push the project to GitHub.
2. In the Render dashboard, connect the GitHub account that owns the repository and select **New → Blueprint**.
3. Select this repository and the `main` branch.
4. Confirm the root Blueprint path as `render.yaml`.
5. Deploy the Blueprint.
6. Share the generated `https://...onrender.com` URL with users.

Render builds the Docker image, starts FastAPI using the assigned `PORT`, and checks readiness through `/api/health`. Since the model is included in the image, users do not need Python, Poetry, or Docker installed on their computers.
