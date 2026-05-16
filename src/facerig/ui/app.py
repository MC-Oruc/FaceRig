"""Minimal Streamlit UI placeholder for emotion and blendshape testing."""

import streamlit as st

EMOTIONS = ["angry", "happy", "sad", "fear", "surprise", "disgust", "neutral"]


def main() -> None:
    st.set_page_config(page_title="FaceRig Training UI", layout="wide")
    st.title("FaceRig Training UI")

    st.sidebar.header("Emotion Input")
    values = {name: st.sidebar.slider(name, 0.0, 1.0, 0.0, 0.001) for name in EMOTIONS}

    st.subheader("Current Parameters")
    st.json(values)

    st.subheader("Model Output")
    st.info("Placeholder. Load ONNX/PyTorch model here after training.")


if __name__ == "__main__":
    main()
