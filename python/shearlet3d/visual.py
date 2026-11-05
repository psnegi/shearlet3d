"""Optional visualization only; numerical imports never import Matplotlib.

Functions construct figures/animations and return them without calling show().
The caller selects a GUI or headless Matplotlib backend. Playback uses volume
frame-rate metadata when available, otherwise a documented 30 FPS fallback.
"""
import numpy as np


def _data(volume):
    return np.asarray(volume.data if hasattr(volume, "frame_rate") else volume)


def _limits(data_range):
    if np.isscalar(data_range):
        lo, hi = 0.0, float(data_range)
    else:
        lo, hi = map(float, data_range)
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("data_range must be a positive finite peak or (minimum, maximum)")
    return lo, hi


def view(volume, *, data_range, fps=None):
    """Return (figure, animation) for grayscale or a tuple of three RGB volumes.

    ``data_range`` is explicit for all dtypes. RGB scaling is display-only;
    numerical volume intensities are never changed.
    """
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation
    lo, hi = _limits(data_range)
    channels = volume if isinstance(volume, tuple) else (volume,)
    if len(channels) not in (1, 3):
        raise ValueError("RGB playback requires a tuple of exactly three volumes")
    arrays = [_data(channel) for channel in channels]
    if any(array.ndim != 3 or 0 in array.shape for array in arrays):
        raise ValueError("playback expects nonempty [row,column,frame] volumes")
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("RGB channel volumes must have identical shapes")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("playback input contains nonfinite samples")
    if fps is None:
        fps = getattr(channels[0], "frame_rate", None) or 30.0
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    rgb = len(arrays) == 3

    def frame(index):
        if rgb:
            pixels = np.stack([a[:, :, index] for a in arrays], axis=-1)
            return np.clip((pixels.astype(np.float64) - lo) / (hi - lo), 0.0, 1.0)
        return arrays[0][:, :, index]

    figure, axes = plt.subplots()
    image = axes.imshow(frame(0), **({} if rgb else {"cmap": "gray", "vmin": lo, "vmax": hi}))
    title = axes.set_title("Frame 1")
    axes.set_axis_off()

    def update(index):
        image.set_data(frame(index))
        title.set_text(f"Frame {index + 1}")
        return image, title

    animation = FuncAnimation(figure, update, frames=arrays[0].shape[2], interval=1000.0 / fps, blit=False)
    return figure, animation


def plot_points(volume, *, threshold=0.5):
    """Return (figure, axes) with all above-threshold voxels in one scatter call."""
    from matplotlib import pyplot as plt
    array = _data(volume)
    if array.ndim != 3 or 0 in array.shape or not np.isfinite(array).all():
        raise ValueError("point plotting expects a finite nonempty rank-3 volume")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    points = np.argwhere(array > threshold)
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    axes.scatter(points[:, 0], points[:, 1], points[:, 2], c=array[tuple(points.T)], s=2)
    axes.set(xlabel="row", ylabel="column", zlabel="frame",
             xlim=(0, max(array.shape[0] - 1, 1)),
             ylim=(0, max(array.shape[1] - 1, 1)),
             zlim=(0, max(array.shape[2] - 1, 1)))
    return figure, axes
