from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
from diffusers import AutoPipelineForText2Image
from huggingface_hub import snapshot_download


MODEL_ID = "stabilityai/sd-turbo"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "sd-turbo"


@st.cache_resource(show_spinner="Downloading or loading SD-Turbo...")
def download_model() -> str:
    return snapshot_download(repo_id=MODEL_ID, local_dir=MODEL_DIR)


@st.cache_resource(show_spinner="Loading SD-Turbo...")
def load_pipeline() -> tuple[AutoPipelineForText2Image, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipeline = AutoPipelineForText2Image.from_pretrained(
        download_model(),
        torch_dtype=dtype,
    )
    pipeline.to(device)
    return pipeline, device


st.set_page_config(page_title="Local Turbo Image Generator", page_icon="🎨")
download_model()
st.title("Text to Image with SD-Turbo")
st.write(
    "Generate an image from a prompt with the Hugging Face "
    "`stabilityai/sd-turbo` model running on this machine."
)

with st.sidebar:
    st.header("Generation settings")
    image_size = st.select_slider(
        "Image size",
        options=[256, 320, 384, 448, 512, 576, 640, 704, 768],
        value=512,
    )
    inference_steps = st.slider("Inference steps", min_value=1, max_value=4, value=2)
    seed = st.number_input("Seed", min_value=0, max_value=2**32 - 1, value=42)
    st.caption("SD-Turbo is designed for 1–4 steps and guidance scale 0.")

prompt = st.text_area(
    "Describe the image you want to create",
    placeholder="A tiny cabin beside a lake at sunrise, soft watercolor",
    height=100,
)

if st.button("Generate image", type="primary", disabled=not prompt.strip()):
    try:
        pipeline, device = load_pipeline()
        generator = torch.Generator(device=device).manual_seed(int(seed))
        with st.spinner("Generating image..."):
            result = pipeline(
                prompt=prompt.strip(),
                height=image_size,
                width=image_size,
                num_inference_steps=inference_steps,
                guidance_scale=0.0,
                generator=generator,
            )
        image = result.images[0]
        st.image(image, caption=prompt.strip(), use_container_width=True)

        image_bytes = BytesIO()
        image.save(image_bytes, format="PNG")
        st.download_button(
            "Download PNG",
            data=image_bytes.getvalue(),
            file_name="sd-turbo-generated.png",
            mime="image/png",
        )
        st.caption(f"Model: `{MODEL_ID}` · Device: `{device}` · Seed: `{seed}`")
    except Exception as error:
        st.error("Image generation failed. Check the model, dependencies, and available memory.")
        st.exception(error)
