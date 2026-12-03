
import os
import sys
import tempfile

import streamlit as st

# Make the project root accessible
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.audio_processor import AudioProcessor


st.set_page_config(
    page_title="AUDIOX AI | Speech Enhancement",
    page_icon="🎧",
    layout="centered"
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


uploaded_file = st.file_uploader(
    "Upload your noisy WAV audio",
    type=["wav"]
)


if uploaded_file is not None:

    st.success(f"Uploaded: {uploaded_file.name}")

    st.audio(
        uploaded_file.getvalue(),
        format="audio/wav"
    )

    if st.button("✨ Enhance Audio", use_container_width=True):

        with st.spinner("Enhancing your audio..."):

            try:
                processor = load_processor()

                with tempfile.TemporaryDirectory() as temp_dir:

                    input_path = os.path.join(
                        temp_dir,
                        "input.wav"
                    )

                    output_path = os.path.join(
                        temp_dir,
                        "enhanced_audio.wav"
                    )

                    with open(input_path, "wb") as f:
                        f.write(uploaded_file.getvalue())

                    processor.enhance_audio(
                        input_path=input_path,
                        output_path=output_path
                    )

                    with open(output_path, "rb") as f:
                        enhanced_audio = f.read()

                st.success("Audio enhancement completed!")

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

            except Exception as e:
                st.error(f"Enhancement failed: {e}")


st.divider()

st.caption(
    "AUDIOX AI | Deep Learning-Based Speech Enhancement"
)
