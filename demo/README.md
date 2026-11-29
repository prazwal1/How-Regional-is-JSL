# Demo

Live: [https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/](https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/) (Azure Container Apps, image `xeroxz/jsl-demo`).

Gradio web app for the final model. Three tabs:

- **Recognize**: upload or record a clip of one signer and get the top-5 of the 100 words, plus the extracted skeleton.
- **Regional explorer**: pick a word (sorted from most to least regional) to see a map of the seven prefectures and
  the averaged sign of each prefecture.
- **Results**: accuracy of the four models and the cost of an unseen prefecture.

## Run locally

    uv sync --extra extract --extra model --extra demo
    uv run python demo/app.py                    # opens http://127.0.0.1:7860
    uv run python demo/app.py --share            # temporary public gradio.live link
    uv run python demo/app.py --selftest [clip.mp4]

## Run with Docker

Build from the repository root (the build needs `outputs/final_model/`, which is git-ignored, so build from your
local checkout, not from a fresh clone):

    docker build -t jsl-demo .
    docker run --rm -p 7860:7860 jsl-demo        # open http://localhost:7860

The image is CPU only (about 1.5 GB). One clip takes a few seconds on 2 vCPU. Settings via environment variables:
`PORT` (default 7860), `HOST` (default 0.0.0.0 in the image).

## Host in the cloud

The browser only allows the webcam on HTTPS pages (or localhost). All the options below give HTTPS. On a phone,
"upload" also offers the camera, so you can record there and skip the laptop webcam.

**Azure Container Apps** (HTTPS and a public URL out of the box):

    az group create -n rg-jsl-demo -l southeastasia
    az containerapp up -n jsl-demo -g rg-jsl-demo -l southeastasia --source . \
        --ingress external --target-port 7860
    az containerapp update -n jsl-demo -g rg-jsl-demo --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1

`--source .` builds the Dockerfile in Azure Container Registry from your local folder. Keep `--max-replicas 1`:
Gradio keeps session state in memory, so several replicas need sticky sessions. `--min-replicas 0` scales to zero
when idle (the first request after idle then waits about 20 to 40 s).

**Hugging Face Spaces**: create a Docker Space and push the repository files (including `outputs/final_model/` and
`demo/assets/`). Spaces reads the Dockerfile and serves port 7860.

**Any VM**: install Docker, `docker run -d --restart unless-stopped -p 7860:7860 jsl-demo`, and put Caddy or nginx
with a certificate in front for HTTPS.

It follows the browser's light or dark setting, including the map, chart and animations. It limits uploads to 60 MB and processes at most 15 s of video per clip.

## Notes

- Needs `outputs/final_model/` (from `uv run python -m jslr.final_model`).
- After startup, the app renders every word's animation in the background (about 2 minutes on one core), so
  the explorer then switches words instantly. Set `JSL_WARM_CACHE=0` to turn this off.
- `demo/assets/` holds only aggregates: mean skeletons per prefecture and word (each over 12 to 20 signers), the
  per-word variation scores, the LOPO table, and a Japan coastline (Natural Earth, public domain). Rebuild the
  skeletons and scores with `python demo/build_assets.py` (needs the local feature cache). No per-signer data,
  landmark files or corpus video are in it or in the Docker image.
- The recognizer runs MediaPipe Holistic on the whole frame with the corpus pipeline's preprocessing. It was trained
  on one studio setup, so webcam clips usually score below the corpus numbers.
