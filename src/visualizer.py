from pathlib import Path
import wave
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

try:
    import soundfile as sf

    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

PALETTE = {
    "deep_navy": "#030A8C",
    "royal_blue": "#0756F2",
    "sky_blue": "#0785F2",
    "yellow": "#D9CC1A",
    "ink_black": "#0D0D0D",
    "enhanced_green": "#16A34A",
}

SPECTROGRAM_CMAP = LinearSegmentedColormap.from_list(
    "audiox_spec",
    [
        PALETTE["ink_black"],
        PALETTE["deep_navy"],
        PALETTE["royal_blue"],
        PALETTE["sky_blue"],
        PALETTE["yellow"],
    ],
)

CANDIDATE_FONT_FILES = [
    Path("assets/SchibstedGrotesk-Regular.ttf"),
    Path("assets/SpaceGrotesk-Regular.ttf"),
    Path("assets/PlusJakartaSans-Regular.ttf"),
]

PREFERRED_SYSTEM_FONTS = (
    "Space Grotesk",
    "Schibsted Grotesk",
    "Plus Jakarta Sans",
    "Inter",
    "Liberation Sans",
)


def resolve_font_family() -> str:
    for font_file in CANDIDATE_FONT_FILES:
        if font_file.exists():
            font_manager.fontManager.addfont(str(font_file))
            return font_manager.FontProperties(fname=str(font_file)).get_name()

    available_names = {f.name for f in font_manager.fontManager.ttflist}
    for name in PREFERRED_SYSTEM_FONTS:
        if name in available_names:
            return name

    return "DejaVu Sans"


FONT_FAMILY = resolve_font_family()
plt.rcParams["font.family"] = FONT_FAMILY


def load_audio_samples(audio_path: str | Path) -> tuple[np.ndarray, int]:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if HAS_SOUNDFILE:
        data, sr = sf.read(str(path), always_2d=True)
        mono = np.mean(data, axis=1).astype(np.float32)
    else:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())

        dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
        if sampwidth not in dtype_map:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        arr = np.frombuffer(raw, dtype=dtype_map[sampwidth]).astype(np.float32)
        max_val = float(np.iinfo(dtype_map[sampwidth]).max)
        arr = arr / max_val
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        mono = arr

    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = mono / peak

    return mono, int(sr)


def minmax_envelope(
    samples: np.ndarray, sr: int, target_bins: int = 900
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if samples.size == 0 or sr <= 0:
        return np.array([]), np.array([]), np.array([])

    duration = samples.size / float(sr)
    n_bins = min(target_bins, samples.size)
    edges = np.linspace(0, samples.size, n_bins + 1, dtype=int)

    mins = np.empty(n_bins, dtype=np.float32)
    maxs = np.empty(n_bins, dtype=np.float32)
    for i in range(n_bins):
        chunk = samples[edges[i] : edges[i + 1]]
        if chunk.size == 0:
            idx = min(edges[i], samples.size - 1)
            chunk = samples[idx : idx + 1]
        mins[i] = np.min(chunk)
        maxs[i] = np.max(chunk)

    time_axis = np.linspace(0.0, duration, n_bins)
    return time_axis, mins, maxs


def render_waveforms(
    orig_samples: np.ndarray,
    orig_sr: int,
    enh_samples: np.ndarray | None = None,
    enh_sr: int | None = None,
):
    has_enh = enh_samples is not None and enh_samples.size > 0 and (enh_sr or 0) > 0
    rows = 2 if has_enh else 1

    orig_t, orig_min, orig_max = minmax_envelope(orig_samples, orig_sr, target_bins=900)
    max_amp = (
        float(np.max(np.abs(np.concatenate([orig_min, orig_max]))))
        if orig_t.size
        else 1.0
    )

    if has_enh:
        enh_t, enh_min, enh_max = minmax_envelope(enh_samples, enh_sr, target_bins=900)
        enh_peak = (
            float(np.max(np.abs(np.concatenate([enh_min, enh_max]))))
            if enh_t.size
            else 0.0
        )
        max_amp = max(max_amp, enh_peak, 0.05)
        max_time = max(
            float(orig_t[-1]) if orig_t.size else 0.0,
            float(enh_t[-1]) if enh_t.size else 0.0,
        )
    else:
        max_time = float(orig_t[-1]) if orig_t.size else 0.0
        max_amp = max(max_amp, 0.05)

    fig, axes = plt.subplots(
        rows,
        1,
        figsize=(10, 4.2 if has_enh else 2.4),
        sharex=True,
        sharey=True,
        facecolor="#FFFFFF",
    )
    if rows == 1:
        axes = [axes]

    def _draw_trace(ax, t, lo, hi, color, label):
        ax.set_facecolor("#F8FAFC")
        ax.fill_between(t, lo, hi, color=color, alpha=0.88, linewidth=0.6, label=label)
        ax.axhline(0, color=PALETTE["royal_blue"], alpha=0.25, linewidth=0.7)
        ax.set_xlim(0.0, max(max_time, 0.1))
        ax.set_ylim(-max_amp * 1.08, max_amp * 1.08)
        ax.set_ylabel("Amplitude", fontsize=9, color=PALETTE["ink_black"])
        ax.tick_params(colors=PALETTE["ink_black"], labelsize=8)
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#E2E8F0",
            fontsize=8,
        )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    _draw_trace(
        axes[0],
        orig_t,
        orig_min,
        orig_max,
        PALETTE["ink_black"],
        "Original (Before Enhancement)",
    )

    if has_enh:
        _draw_trace(
            axes[1],
            enh_t,
            enh_min,
            enh_max,
            PALETTE["enhanced_green"],
            "Enhanced (After Enhancement)",
        )

    axes[-1].set_xlabel("Time (s)", fontsize=9, color=PALETTE["ink_black"])
    fig.tight_layout()
    return fig


def render_spectrograms(
    orig_samples: np.ndarray,
    orig_sr: int,
    enh_samples: np.ndarray | None = None,
    enh_sr: int | None = None,
):
    has_enh = enh_samples is not None and enh_samples.size > 0 and (enh_sr or 0) > 0
    cols = 2 if has_enh else 1

    fig, axes = plt.subplots(
        1,
        cols,
        figsize=(11, 3.8),
        sharey=True,
        facecolor=PALETTE["ink_black"],
    )
    if cols == 1:
        axes = [axes]

    signals = [(orig_samples, orig_sr)] + ([(enh_samples, enh_sr)] if has_enh else [])
    spec_data = []

    for samples, sr in signals:
        nfft = min(1024, max(128, 1 << int(np.floor(np.log2(max(samples.size, 128))))))
        noverlap = nfft // 2
        pxx, freqs, bins, _ = plt.mlab.specgram(samples, NFFT=nfft, Fs=sr, noverlap=noverlap)
        db = 10.0 * np.log10(np.maximum(pxx, 1e-12))
        spec_data.append((db, freqs / 1000.0, bins))

    vmax = max(float(np.percentile(item[0], 99)) for item in spec_data)
    vmin = max(
        vmax - 65.0,
        min(float(np.percentile(item[0], 5)) for item in spec_data),
    )

    titles = ["Original Spectrogram"] + (["Enhanced Spectrogram"] if has_enh else [])
    last_mesh = None

    for idx, (ax, (db, freqs_khz, bins), title) in enumerate(zip(axes, spec_data, titles)):
        ax.set_facecolor(PALETTE["ink_black"])
        last_mesh = ax.pcolormesh(
            bins,
            freqs_khz,
            db,
            shading="gouraud",
            cmap=SPECTROGRAM_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, color="#FFFFFF", fontsize=10, pad=8)
        ax.set_xlabel("Time, seconds", color="#FFFFFF", fontsize=9)
        if idx == 0:
            ax.set_ylabel("Frequency, kHz", color="#FFFFFF", fontsize=9)
        ax.tick_params(colors="#FFFFFF", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(PALETTE["royal_blue"])
            spine.set_linewidth(0.8)

    cbar = fig.colorbar(last_mesh, ax=axes, pad=0.02, aspect=22)
    cbar.set_label("Amplitude, dB", color="#FFFFFF", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#FFFFFF", labelsize=8)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#FFFFFF")

    fig.tight_layout()
    return fig
