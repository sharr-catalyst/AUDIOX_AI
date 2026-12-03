 
import os
from clearvoice import ClearVoice


class AudioProcessor:
    def __init__(self):
        """Load the pretrained speech enhancement model."""
        print("Loading AUDIOX AI model...")

        self.model = ClearVoice(
            task="speech_enhancement",
            model_names=["FRCRN_SE_16K"]
        )

        print("AUDIOX AI model loaded successfully!")

    def enhance_audio(self, input_path, output_path):
        """Enhance a noisy speech recording."""

        if not os.path.isfile(input_path):
            raise FileNotFoundError(
                f"Audio file not found: {input_path}"
            )

        if not input_path.lower().endswith(".wav"):
            raise ValueError("Input must be a WAV file.")

        os.makedirs(
            os.path.dirname(output_path) or ".",
            exist_ok=True
        )

        enhanced = self.model(
            input_path=input_path,
            online_write=False
        )

        self.model.write(
            enhanced,
            output_path=output_path
        )

        if not os.path.isfile(output_path):
            raise RuntimeError("Enhanced audio was not created.")

        return output_path
