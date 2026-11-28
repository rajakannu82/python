# Local SD-Turbo Text-to-Image

A Streamlit app that generates images locally with Hugging Face's
[`stabilityai/sd-turbo`](https://huggingface.co/stabilityai/sd-turbo) model.
The model files are downloaded from Hugging Face into the project-root
`models/sd-turbo` folder when the app starts. The app loads the pipeline from
that local folder when generating an image. An internet connection is needed
for the initial download.

## Setup

Use Python 3.10 or newer. From this directory, create and activate a virtual
environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the PyTorch build that matches your CUDA
version from the [PyTorch install selector](https://pytorch.org/get-started/locally/)
before installing the remaining requirements. Without a supported GPU, the app
runs on CPU and generation will be slower.

## Run

```powershell
streamlit run text_to_image.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
Enter a prompt, select an image size and 1–4 inference steps, then click
**Generate image**. The generated PNG can be downloaded from the page.

The app uses SD-Turbo's recommended guidance scale of `0.0`. Larger images and
CPU inference require more time and memory.
