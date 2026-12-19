# SeatSeek

Use a photo of a chair you like to find a sofa in the same style, or start with a sofa and look for a chair. SeatSeek reuses the same crop and turns visible details into an editable shopping phrase.

![20-second SeatSeek walkthrough showing a chair photo crop, sofa matches from the same photo, and Shop this match filling an editable phrase for Google Shopping or Amazon.](demo/style-walkthrough.gif)

[Try SeatSeek in Codespaces](#try-seatseek-in-github-codespaces) · [Open the example search on Google Shopping](https://www.google.com/shopping?q=olive+green+upholstered+sofa+with+a+rounded+back&gl=in&hl=en)

## Retrieval benchmarks

Each seed-42 run evaluated how often pretrained CLIP ViT-B/32 retrieved another photo of the same product across 2,000 held-out photos per category from the Stanford Online Products test split. [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32)

| Category | Products | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Chairs | 356 | 77.15% | 88.15% | 91.45% |
| Sofas | 420 | 69.60% | 81.50% | 85.00% |

The first result showed a different product for 457 chair queries and 608 sofa queries. The chair notebook displays a sample of misses alongside the first correct match.

## Run SeatSeek with Docker Compose

With Docker Compose installed, extract the Stanford Online Products archive to `data/Stanford_Online_Products/`. Set `SEATSEEK_CATALOGUE_DIR` to use another directory. Then build and start the stack from the project root.

```sh
docker compose up --build -d --wait --wait-timeout 600
docker compose run --rm -e HF_HUB_OFFLINE=1 api python -m ml.index_catalogue index --stanford-test-sample 2000
```

Open `http://127.0.0.1:8080` for the app and `http://127.0.0.1:8080/api/docs` for the API docs. The first startup fetches the CLIP checkpoint. The index command reuses that checkpoint and embeds photos on CPU. For a quick trial, use `--stanford-test-sample 40`. To use your own catalogue, put `catalogue.csv` alongside the images and pass `--manifest /catalogue/catalogue.csv` in place of the sample option.

`docker compose down` stops the stack. The database and downloaded checkpoint are stored in named volumes. Set `SEATSEEK_WEB_PORT` or `SEATSEEK_DB_PORT` to use different local ports. To choose a database password, set `POSTGRES_PASSWORD` before the first startup.

## Run the demo catalog

The [demo catalogue](demo/catalogue.csv) contains 23 chairs and 24 sofas. It includes original generated photos and openly licensed photos of chairs and sofas from Wikimedia Commons. The demo uses its own database under the `seatseek-demo` Compose project. Pick **Chairs** or **Sofas**, then upload an image or use the sample photo for that category. [Photo credits and licenses](demo/photo-credits.md)

```sh
sh scripts/start-demo.sh
```

Open `http://127.0.0.1:8090` to try image search and feedback. SeatSeek gives extra weight to shared colors, shapes, and frame details. The first three matches can show the cues that contributed to their ranking. Use **Find sofas in this style** or **Find chairs in this style** to search the other category with the same crop. Edit the suggested phrase under **Shop for this style**. Both **Compare on Google Shopping** and **Search on Amazon** use that phrase to open results in a new tab. To share a temporary public demo from the running machine, Cloudflare Quick Tunnels can provide a free URL without an account or a domain. The URL works while the tunnel and app are running. [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

The **Search for** menu applies to the current photo and crop, including when you started with a sample. Demo cards show descriptive furniture names so you can tell similar results apart.

Select **Shop this match** on a named result to put its description into the editable shopping field.

For a hosted demo, an Oracle Cloud Always Free Ampere A1 VM can run the same Compose stack. Oracle currently documents an allowance equivalent to 2 OCPUs and 12 GB of RAM in the account’s home region. Capacity varies by region, and Oracle can reclaim idle instances. [Oracle Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

The [image prompts](demo/image-prompts.md) document how the catalogue photos were made.

## Try SeatSeek in GitHub Codespaces

Use a personal GitHub account with included Codespaces usage. If your account has a payment method, set a **$0 Codespaces budget** with **Stop usage when budget limit is reached** enabled before creating the Codespace. [Included usage](https://docs.github.com/en/codespaces/troubleshooting/troubleshooting-included-usage) · [GitHub billing settings](https://github.com/settings/billing)

1. Open the [SeatSeek Codespace creation page](https://codespaces.new/kartikeya-93/SeatSeek/tree/main) and choose a **2-core** machine.
2. In the browser terminal, run `sh scripts/start-demo.sh`. First startup builds the containers, downloads CLIP, and indexes the demo chairs and sofas.
3. In the **Ports** tab, open the **SeatSeek demo** link for port `8090`. To share it, change that port’s visibility to **Public**. The address works while the Codespace is running. [Port forwarding](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)
4. Stop the Codespace when you finish to pause compute usage. Delete it when you’re done with the demo to free up its storage. [Managing Codespaces usage](https://docs.github.com/en/codespaces/troubleshooting/troubleshooting-included-usage)

## Run the baseline

Set up Python 3.11 or newer from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml/requirements.txt
```

Download the Stanford Online Products archive and extract it so `data/Stanford_Online_Products/` contains `Ebay_train.txt`, `Ebay_test.txt`, and the image folder for the category you want to evaluate, `chair_final/` or `sofa_final/`. The archive is about 2.9 GB. Alternatively, pass the extracted folder to `--dataset`. [Stanford project page](https://cvgl.stanford.edu/projects/lifted_struct/) · [Authors’ download mirrors](https://github.com/rksltnl/Deep-Metric-Learning-CVPR16#stanford-online-products-dataset)

```sh
python -m ml.evaluate
python -m ml.evaluate --category sofa
```

The first run downloads the pretrained checkpoint into `data/huggingface/`. The runner automatically selects CUDA, Apple MPS, or CPU. Use `--max-images 40` for a quick trial or `--device cpu` to select the CPU explicitly. Set `--output` to keep runs in separate directories.

To review misses with the images side by side, start `jupyter lab` and open [the baseline notebook](ml/notebooks/01_baseline.ipynb).

## Evaluation protocol

- Select up to 2,000 images using seed 42 and the official test split. Sample whole products with at least two views and check their IDs against the training split.
- Embed each photo once. Rank every other photo by cosine similarity. A match is any image with the query's product ID. Break exact similarity ties by ascending image ID.
- Report Recall@1, Recall@5, and Recall@10 as the share of queries with at least one match in the first 1, 5, or 10 results. Each gallery contains one fewer image than the sample.

The default output folders are `results/clip-vit-b32/` for chairs and `results/clip-vit-b32-sofa/` for sofas. Each contains `metrics.json`, `sample.csv`, and `failures.json`. The failures include each top-1 miss, its top retrieved images, and the rank of its first correct match.

## Review style matches and shopping phrases

The [style review set](ml/fixtures/style_review.json) uses 24 distinct products from the Stanford Online Products test split. Six photos cover each of chair-to-chair, chair-to-sofa, sofa-to-sofa, and sofa-to-chair search. Each case lists two visual cues to check. The photos are loaded from the extracted dataset and are outside the demo catalog.

With the demo running and the Python environment set up, run `python -m ml.evaluate_style`. Open `results/style-review/review.html` to see each reference, the first three results under both rankings, and the shopping phrase. The same folder contains `results.json` with the returned IDs and style cues. Pass `--output` to keep an earlier run for comparison.

Count a result as a close match when it shares both listed cues, and as partial when it shares one. Track how often the first result and any of the first three results are close. Review phrases for the target category, recognizable cues, and details that the photo cannot support, such as a specific material or mechanism. Judge cross-category results on the shared style cues.

In the first run against the 44-photo demo, all 24 searches respected the selected category. Both rankings put the bright red rounded settee first for the bright red wraparound chair, but the shopping phrase omitted the color. Both also missed the thin wire base when retrieving sofas for the gray wire-frame chair. For a gray chaise sectional, both rankings found the right silhouette in beige, and the suggested phrase also said beige. These cases give future changes to frame, color, and phrase recognition specific failures to check.

The [holdout set](ml/fixtures/style_holdout.json) uses 16 different products, four per search direction. It checks the current app on photos outside the 24-case review. Run it against the demo catalog with:

```sh
python -m ml.evaluate_style --manifest ml/fixtures/style_holdout.json --output results/style-review-holdout
```

The initial holdout run surfaced gaps for a straight black armless sofa, a dark brown tufted sectional, and a red button-tufted chair. The black armless sofa received a high-back leather suggestion, and the red sofa reference transferred its color to the chair phrase but lost its button tufting.

After adding those three styles to the catalog, the black armless sofa and red button-tufted armchair ranked first for their reference photos. The dark brown button-tufted sectional ranked third for its reference. These are targeted checks on the cases that motivated the catalog additions. Some other references still ranked an item with the right color and a different shape.

The black sofa and brown sectional also received shape-specific shopping phrases. A follow-up added `button-tufted back` to the red and black armchair suggestions when the photo supported it. The smooth-backed red chair and cream recliner kept their previous phrases in the 24-photo review.

## Build and search the catalogue

Start PostgreSQL with pgvector and set the connection URL in the project environment.

```sh
docker compose up -d --wait db
export SEATSEEK_DATABASE_URL='postgresql://seatseek:seatseek@127.0.0.1:5432/seatseek'
```

Alternatively, apply `db/schema.sql` to a PostgreSQL database with pgvector installed and set `SEATSEEK_DATABASE_URL` to its connection URL. [pgvector setup](https://github.com/pgvector/pgvector#installation)

```sh
python -m ml.index_catalogue index
python -m ml.index_catalogue search /path/to/chair.jpg
```

The index command defaults to the baseline's `sample.csv`. Supply `--manifest` and `--dataset` to index a different catalogue. The CSV needs `product_id` and `path` columns, with each image path relative to the dataset root. The optional `category` column accepts `chair` and `sofa` and defaults to `chair`. The optional `title` column supplies a display name of up to 120 characters. Rerunning the command updates existing paths, keeps their item IDs, and inserts new paths.

Search returns up to 12 photos ranked by cosine similarity. Use `--limit` to change the number of results or `--category sofa` to search the sofa catalogue.

## Run the HTTP API

Start and index the catalogue as above. From the project root, use the same virtual environment and database URL.

```sh
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app
```

Open Swagger UI at `http://127.0.0.1:8000/docs` or make requests with `curl`.

```sh
curl http://127.0.0.1:8000/health
curl -F 'file=@/path/to/chair.jpg' http://127.0.0.1:8000/search
curl -H 'Content-Type: application/json' \
  -d '{"item_id": 1, "is_good": true}' http://127.0.0.1:8000/feedback
```

Use an item `id` from the search response when submitting feedback. Each match includes an `image_url` path for loading its catalogue photo from the same API. Use JPEG, PNG, or WebP for catalogue photos and uploads. Uploads can be up to 10 MiB and 24 megapixels.

Send the same upload to `POST /search/with-shopping` for a response containing `matches` and `shopping_query`. Both search endpoints default to chairs. Add `?category=sofa` to search sofa photos. CLIP scores prepared descriptions and adds details such as padded arms when the photo supports them. A chair photo can also serve as a style reference for a sofa search. SeatSeek carries visual details over while keeping the selected product type. The query is `null` if the text model or tokenizer is unavailable.

The web app sends `style_reference=true` to `/search/with-shopping` to reorder candidates using shared color, shape, and frame cues. The response includes `style_ranked` when this ranking runs and `style_reasons` for matches with shared cues. Each match's `similarity` is its original image cosine score.

Style ranking also gives less weight to a match when the photo and result have clearly different palettes, such as gray and bright red. The overall and upholstery color estimates must agree. An exposed frame or slim base can still carry the match across colors.

The shopping phrase uses separate estimates for the furniture's overall color and upholstery color. When the estimates agree, SeatSeek can add or correct the main color while keeping compatible shades such as olive green or cognac.

The model loads once at startup. Set `SEATSEEK_DATASET_DIR` if the API should serve photos from a custom catalogue root, or `SEATSEEK_DEVICE=cpu` to run inference on CPU.

## Run the React frontend

Keep the catalogue database and API running. From the project root, open a second terminal with Node.js 22.12+ installed.

```sh
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173` to upload a photo or try the built-in sample. Adjust the crop, search for matches, and rate a result. The sample is an AI-generated chair photo.

Vite proxies `/api` to `http://127.0.0.1:8000` in development and preview. Set `SEATSEEK_API_TARGET` before starting Vite if the API uses a different address. Run `npm run build` to bundle the frontend. When serving that build, forward `/api/*` to FastAPI with the `/api` prefix removed.

<details>
<summary>Sample photo generation prompt</summary>

The built-in ImageGen tool generated the photo in `frontend/public/sample-chair.jpg` using this prompt.

> Use case: product-mockup. Asset: hero and searchable sample photo for an editorial furniture search interface. Create a photorealistic magazine-quality image of one sculptural vintage lounge chair with saddle-cognac leather and a dark walnut frame, viewed in a three-quarter angle, centered with its legs completely visible. Set it in a bright minimal studio with a warm muted ochre plaster wall and matching matte floor, a soft diagonal shadow from high window light, realistic materials, and breathing room around the entire chair. Square composition suitable for a web tile. No props, people, text, logos, borders, or watermark.

</details>

## Compare and adapt the retrieval models

Run the research experiment from the project root with the ML environment and the Stanford Online Products chair images.

```sh
python -m ml.train
```

The experiment compares CLIP ViT-B/32 with DINOv2-Small on the same chair photos. It sets aside 15% of the official training product IDs for validation. It uses validation Recall@1, then Recall@5 and Recall@10, to choose a backbone and a training epoch. It evaluates both pretrained models and the selected projection on the original 2,000-photo test sample. [DINOv2 model](https://huggingface.co/facebook/dinov2-small)

The experiment freezes the selected encoder and trains an identity-initialized linear projection with a supervised contrastive loss. Different photos of the same product are positives. The checkpoint stores the projection matrix and its backbone revision. [Supervised contrastive learning](https://arxiv.org/abs/2004.11362)

The seed-42 experiment selected CLIP and epoch eight on validation. Its projection trained on 4,933 photos and used 912 for validation. On the original 2,000-photo catalogue test set it corrected 225 first-result misses and introduced 31 new ones.

| Model | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Pretrained CLIP ViT-B/32 | 77.15% | 88.15% | 91.45% |
| Pretrained DINOv2-Small | 68.00% | 82.00% | 86.20% |
| CLIP ViT-B/32 with learned projection | 86.85% | 93.90% | 95.95% |

`results/metric-learning/` holds `report.json`, `splits.csv`, `projection.npz`, and the before-and-after first-result misses. Use `--epochs`, `--max-train-images`, `--max-validation-images`, and `--max-test-images` for smaller runs. Use `--output` to keep runs in separate folders.
