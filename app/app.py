import os
import sys
import tempfile

import matplotlib.pyplot as plt
import streamlit as st

# Make the project root accessible
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.audio_processor import AudioProcessor
from src.visualizer import (
    FONT_FAMILY,
    load_audio_samples,
    render_spectrograms,
    render_waveforms,
)


st.set_page_config(
    page_title="AUDIOX AI | Speech Enhancement",
    page_icon="🎧",
    layout="centered"
)

st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: "{FONT_FAMILY}", "DejaVu Sans", sans-serif;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎧 AUDIOX AI")
st.subheader("Intelligent Speech Enhancement System")

st.write(
    "Upload noisy speech audio and enhance its clarity "
    "using deep learning."
)

st.info(
    "Current model: FRCRN_SE_16K | "
    "Task: Speech Enhancement | "
    "Supported input: WAV"
)


@st.cache_resource
def load_processor():
    return AudioProcessor()


# Keep enhanced output in session_state so plots and downloads persist across reruns
st.session_state.setdefault("enhanced_audio", None)
st.session_state.setdefault("enhanced_source_name", None)

uploaded_file = st.file_uploader(
    "Upload your noisy WAV audio",
    type=["wav"]
)

if uploaded_file is not None:
    if st.session_state["enhanced_source_name"] != uploaded_file.name:
        st.session_state["enhanced_audio"] = None
        st.session_state["enhanced_source_name"] = uploaded_file.name

    raw_bytes = uploaded_file.getvalue()
    st.success(f"Uploaded: {uploaded_file.name}")

    st.audio(
        raw_bytes,
        format="audio/wav"
    )

    if st.button("✨ Enhance Audio", use_container_width=True):
        with st.spinner("Enhancing your audio..."):
            try:
                processor = load_processor()

                with tempfile.TemporaryDirectory() as temp_dir:
                    input_path = os.path.join(temp_dir, "input.wav")
                    output_path = os.path.join(temp_dir, "enhanced_audio.wav")

                    with open(input_path, "wb") as f:
                        f.write(raw_bytes)

                    processor.enhance_audio(
                        input_path=input_path,
                        output_path=output_path
                    )

                    with open(output_path, "rb") as f:
                        st.session_state["enhanced_audio"] = f.read()

                st.success("Audio enhancement completed!")

            except Exception as e:
                st.error(f"Enhancement failed: {e}")

    enhanced_audio = st.session_state.get("enhanced_audio")

    if enhanced_audio is not None:
        st.subheader("Enhanced Audio")
        st.audio(
            enhanced_audio,
            format="audio/wav"
        )
        st.download_button(
            label="⬇️ Download Enhanced Audio",
            data=enhanced_audio,
            file_name="AUDIOX_enhanced.wav",
            mime="audio/wav",
            use_container_width=True
        )

    # Render Waveforms and Spectrograms from temp files safely
    with tempfile.TemporaryDirectory() as viz_dir:
        orig_viz_path = os.path.join(viz_dir, "orig.wav")
        with open(orig_viz_path, "wb") as f:
            f.write(raw_bytes)

        enh_viz_path = None
        if enhanced_audio is not None:
            enh_viz_path = os.path.join(viz_dir, "enh.wav")
            with open(enh_viz_path, "wb") as f:
                f.write(enhanced_audio)

        st.subheader("Waveforms")
        orig_samples = None
        orig_sr = None
        enh_samples = None
        enh_sr = None

        try:
            orig_samples, orig_sr = load_audio_samples(orig_viz_path)
            if enh_viz_path is not None:
                enh_samples, enh_sr = load_audio_samples(enh_viz_path)

            wf_fig = render_waveforms(
                orig_samples=orig_samples,
                orig_sr=orig_sr,
                enh_samples=enh_samples,
                enh_sr=enh_sr,
            )
            st.pyplot(wf_fig, clear_figure=True)
            plt.close(wf_fig)
        except Exception as exc:
            st.warning(f"Could not render waveform comparison: {exc}")

        st.subheader("Spectrograms")
        try:
            if orig_samples is None or orig_sr is None:
                orig_samples, orig_sr = load_audio_samples(orig_viz_path)
            if enh_viz_path is not None and (enh_samples is None or enh_sr is None):
                enh_samples, enh_sr = load_audio_samples(enh_viz_path)

            spec_fig = render_spectrograms(
                orig_samples=orig_samples,
                orig_sr=orig_sr,
                enh_samples=enh_samples,
                enh_sr=enh_sr,
            )
            st.pyplot(spec_fig, clear_figure=True)
            plt.close(spec_fig)
        except Exception as exc:
            st.warning(f"Could not render spectrograms: {exc}")


st.divider()

st.caption(
    "AUDIOX AI | Deep Learning-Based Speech Enhancement"
)
