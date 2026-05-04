# ImageCaption AI — Production-Ready MERN + VGG16+LSTM

A full-stack image captioning web application built from a Jupyter notebook (VGG16 + LSTM on Flickr8k). This project preserves 100% of the original research logic, splits it into modular Python scripts for academic demonstration, and wraps it in a production-grade MERN stack with a FastAPI ML microservice.

---

## 1. Architecture & Data Flow

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   React Frontend │────▶  Express Server  │────▶  FastAPI ML    │
│   (Vite + TW)   │     │  (Node.js)       │     │  (TensorFlow)   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
         ▲                       │                         │
         │                       ▼                         ▼
         │               ┌──────────────────┐     ┌─────────────────┐
         └───────────────│    MongoDB       │     │  Pre-trained    │
                        │   (Mongoose)     │     │  Artifacts      │
                        └──────────────────┘     │  .keras/.pkl    │
                                                  └─────────────────┘
```

**Request Flow:**
1. User uploads image via React drag-and-drop
2. Express receives multipart upload, validates (max 5MB, JPG/PNG/WebP)
3. Express proxies image to FastAPI `/predict`
4. FastAPI extracts VGG16 features, runs LSTM decoder, returns caption
5. Express stores result in MongoDB, returns JSON to React
6. React displays caption + confidence, updates history grid

---

## 2. Python Pipeline Structure (01–12)

Each script maps to original notebook cells and can be run independently for classroom demos.

| Script | Notebook Cell | Purpose | CLI Example |
|--------|---------------|---------|-------------|
| `01_setup_paths.py` | [3] | Configure BASE_DIR, WORKING_DIR, artifact paths | `python 01_setup_paths.py --validate` |
| `02_download_data.py` | [2] | Download Flickr8k via kagglehub | `python 02_download_data.py --output ./data` |
| `03_extract_features.py` | [4,5,6,7] | VGG16 feature extraction (4096-dim) | `python 03_extract_features.py --mode extract` |
| `04_load_captions.py` | [8,9,10,11] | Parse captions.txt into mapping dict | `python 04_load_captions.py` |
| `05_clean_captions.py` | [12,13] | Clean captions, fix `\s+` regex with raw string | `python 05_clean_captions.py --inspect` |
| `06_build_tokenizer.py` | [14-19] | Fit Tokenizer, save vocab_size, max_length | `python 06_build_tokenizer.py` |
| `07_model_architecture.py` | [22] | Define Encoder-Decoder, export plot | `python 07_model_architecture.py --plot` |
| `08_data_generator.py` | [21] | Batch generator yielding (X1,X2), y | `python 08_data_generator.py --demo` |
| `09_train_model.py` | [20,23,24] | 30-epoch loop, gc.collect, clear_session | `python 09_train_model.py --epochs 30` |
| `10_evaluate_bleu.py` | [27] | BLEU-1 & BLEU-2 scoring on test set | `python 10_evaluate_bleu.py` |
| `11_predict_caption.py` | [25,26] | Greedy inference with post-padding | Import module |
| `12_demo_inference.py` | [30,31] | Single-image prediction + matplotlib | `python 12_demo_inference.py --image img.jpg` |

### Quick Sequential Demo (for presentations)

```bash
cd python_pipeline
python 01_setup_paths.py --validate
python 02_download_data.py --verify-only
python 03_extract_features.py --mode extract
python 04_load_captions.py
python 05_clean_captions.py --inspect
python 06_build_tokenizer.py
python 07_model_architecture.py --plot
python 08_data_generator.py --demo
python 09_train_model.py --epochs 30
python 10_evaluate_bleu.py
python 12_demo_inference.py --image 1001773457_577c3a7d70.jpg --no-plot
```

---

## 3. Core Code Blocks

### 3.1 FastAPI Inference (`ml_service/main.py`)

```python
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    feature = extract_feature_from_upload(file)
    caption = predict_caption(caption_model, feature, tokenizer, max_length)
    return {"success": True, "caption": caption, "confidence": ...}
```

**Key fixes from notebook:**
- `padding='post'` in `predict_caption()` matches training generator
- Raw string `r"\s+"` fixes SyntaxWarning in cleaning step
- VGG16 feature extractor loaded once at startup (lifespan)

### 3.2 Express Routes (`server/routes/`)

- `POST /api/upload` — proxy to ML service, store in MongoDB
- `GET /api/captions` — paginated caption records
- `GET /api/history` — recent history with optional user filter
- `DELETE /api/history/:id` — remove record

### 3.3 Mongoose Model (`server/models/ImageRecord.js`)

```javascript
const ImageRecordSchema = new mongoose.Schema({
  imageUrl: String,
  predictedCaption: String,
  actualCaptions: [String],
  userId: String,
  confidence: Number,
  modelVersion: { type: String, default: 'vgg16_lstm' }
}, { timestamps: true });
```

### 3.4 React Components (`src/components/`)

- **Upload.tsx** — Drag-and-drop zone with validation, preview, loading state
- **CaptionDisplay.tsx** — Shows generated caption with confidence badge
- **History.tsx** — Grid of recent predictions with delete action

---

## 4. Docker Compose & Environment Setup

### Prerequisites

- Docker & Docker Compose
- Pre-trained artifacts in `./artifacts/`:
  - `best_model.keras`
  - `tokenizer.pkl`
  - `features.pkl` (optional, for retraining)

### Environment Variables

Create `.env` in project root:

```bash
JWT_SECRET=your_random_secret_here
```

### Run Everything

```bash
# Build and start all services
docker-compose up --build

# Services:
# - Frontend (Nginx)    -> http://localhost
# - Express API         -> http://localhost:5000
# - FastAPI ML Service  -> http://localhost:8000
# - MongoDB             -> localhost:27017
```

### Development (without Docker)

```bash
# 1. Start MongoDB locally
# 2. Start ML Service
cd ml_service
pip install -r requirements.txt
python main.py

# 3. Start Express Server
cd server
npm install
npm run dev

# 4. Start React Frontend
cd ..
npm install
npm run dev
```

---

## 5. Step-by-Step Demo & Presentation Guide

### For Instructors / Students

**Goal:** Demonstrate each neural network pipeline stage sequentially.

1. **Setup (01)** — Show directory structure, explain BASE_DIR vs WORKING_DIR
2. **Data Acquisition (02)** — Show Flickr8k download, discuss dataset size
3. **Feature Extraction (03)** — Run VGG16, explain 4096-dim vector, show `features.pkl`
4. **Caption Loading (04)** — Parse CSV, build mapping, show 5 captions per image
5. **Text Cleaning (05)** — Before/after comparison, highlight `re.sub(r"\s+", " ", ...)` fix
6. **Tokenizer (06)** — Show vocab_size (~8485), max_length (35), word index sample
7. **Model Architecture (07)** — Display encoder-decoder diagram, explain LSTM + merge
8. **Data Generator (08)** — Demo one batch: X1 shape (2,4096), X2 shape (2,35), y shape (2,8485)
9. **Training (09)** — Run 1-2 epochs live, show loss dropping, explain `clear_session()` every 5 epochs
10. **Evaluation (10)** — Show BLEU-1 (~0.55) and BLEU-2 (~0.33) scores
11. **Inference Demo (12)** — Pick any test image, compare actual vs predicted

### Web App Demo

1. Open React frontend at `http://localhost`
2. Drag-and-drop any image (JPG/PNG/WebP, <5MB)
3. Watch loading state → caption appears with confidence
4. Show History grid updating in real-time
5. Show MongoDB records via `GET /api/history`

---

## 6. Project Tree

```
.
├── docker-compose.yml
├── Dockerfile                # React + nginx
├── nginx.conf
├── .env
├── README.md
│
├── python_pipeline/          # Academic demo scripts (01-12)
│   ├── 01_setup_paths.py
│   ├── 02_download_data.py
│   ├── 03_extract_features.py
│   ├── 04_load_captions.py
│   ├── 05_clean_captions.py
│   ├── 06_build_tokenizer.py
│   ├── 07_model_architecture.py
│   ├── 08_data_generator.py
│   ├── 09_train_model.py
│   ├── 10_evaluate_bleu.py
│   ├── 11_predict_caption.py
│   ├── 12_demo_inference.py
│   └── __init__.py
│
├── ml_service/               # FastAPI inference microservice
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
│
├── server/                   # Express.js backend
│   ├── Dockerfile
│   ├── server.js
│   ├── .env
│   ├── package.json
│   ├── models/
│   │   └── ImageRecord.js
│   ├── routes/
│   │   ├── upload.js
│   │   ├── captions.js
│   │   └── history.js
│   ├── middleware/
│   │   ├── upload.js
│   │   ├── errorHandler.js
│   │   └── rateLimiter.js
│   └── utils/
│       └── logger.js
│
└── src/                      # React frontend (Vite + Tailwind + shadcn)
    ├── App.tsx
    ├── main.tsx
    ├── pages/
    │   └── Home.tsx
    ├── components/
    │   ├── Upload.tsx
    │   ├── CaptionDisplay.tsx
    │   └── History.tsx
    ├── services/
    │   └── api.ts
    └── types/
        └── index.ts
```

---

## 7. Constraints & Best Practices Observed

- ✅ Model files NEVER exposed in frontend bundle
- ✅ All secrets in `.env` (ports, DB URIs, service URLs, JWT)
- ✅ Structured logging (Winston/Morgan for Node, logging for Python)
- ✅ Error boundaries via Express errorHandler
- ✅ Rate limiting on upload and API routes
- ✅ CORS enabled for development
- ✅ Input validation: file type, file size, image dimensions
- ✅ Training fully separate from inference
- ✅ FastAPI startup loads artifacts once (lifespan) for efficient reuse
- ✅ `padding='post'` fixed and consistent across training + inference

---

## 8. License

MIT — Academic and commercial use permitted. Attribution to original Flickr8k dataset and Kaggle authors appreciated.
