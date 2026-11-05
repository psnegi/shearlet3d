# SPDX-License-Identifier: MIT OR Apache-2.0
"""Private original-data galleries and unconditional original-synthetic evidence."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np


def render_case(directory: Path, *, clean: np.ndarray, observation: np.ndarray,
                reference: np.ndarray, native: np.ndarray, metrics: dict[str, Any],
                label: str, synthetic: bool = False) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Gallery generation requires the visual developer extra: python -m pip install matplotlib") from exc
    directory.mkdir(mode=0o700 if not synthetic else 0o755,parents=True,exist_ok=True)
    frames = [23,47] if synthetic and clean.shape[2] >= 48 else [0,1,95,190,191]
    frames = [frame for frame in dict.fromkeys(frames) if frame < clean.shape[2]]
    if not frames:
        frames = [clean.shape[2]//2]
    arrays = [clean,observation,reference,native]
    names = ["Clean","Noisy","Octave reference","Native"]
    residual_scale = max(float(np.max(np.abs(array[:,:,frames]-clean[:,:,frames]))) for array in arrays[1:])
    residual_scale = max(residual_scale,np.finfo(float).eps)
    outputs = []
    for frame in frames:
        fig,axes = plt.subplots(2,4,figsize=(16,8),squeeze=False)
        fig.suptitle(f"{label}; frame {frame+1} (one-based); fixed display [0,255]")
        for column,(name,array) in enumerate(zip(names,arrays)):
            axes[0,column].imshow(array[:,:,frame],cmap="gray",vmin=0,vmax=255,origin="upper")
            summary = ""
            if column:
                metric_name = ["", "observation", "reference", "native"][column]
                row = metrics[metric_name]["per_frame"][frame]
                summary = f"\nPSNR {row['psnr_db']} dB; SNR {row['snr_db']} dB; RMSE {row['rmse']:.5g}"
            axes[0,column].set_title(name+summary,fontsize=9)
            if column:
                axes[1,column].imshow(array[:,:,frame]-clean[:,:,frame],cmap="coolwarm",
                                     vmin=-residual_scale,vmax=residual_scale,origin="upper")
                axes[1,column].set_title(f"Raw residual; common ±{residual_scale:.5g}")
            else:
                axes[1,column].imshow(array[:,:,frame],cmap="gray",vmin=0,vmax=255,origin="upper")
                axes[1,column].set_title("Clean (no residual)")
            for row_axes in axes[:,column]:
                row_axes.set_xlabel("column")
                row_axes.set_ylabel("row")
        fig.tight_layout()
        filename = f"frame_{frame+1:03d}.png"
        fig.savefig(directory/filename,dpi=130)
        plt.close(fig)
        outputs.append(filename)
        # Fixed central-half crop, never a hand-selected favorable location.
        r0,r1=clean.shape[0]//4,3*clean.shape[0]//4
        c0,c1=clean.shape[1]//4,3*clean.shape[1]//4
        fig,axes=plt.subplots(1,4,figsize=(12,3))
        for ax,name,array in zip(axes,names,arrays):
            ax.imshow(array[r0:r1,c0:c1,frame],cmap="gray",vmin=0,vmax=255,origin="upper",
                      extent=[c0,c1,r1,r0])
            ax.set_title(name)
            ax.set_xlabel("column")
            ax.set_ylabel("row")
        fig.suptitle(f"{label}; frame {frame+1}; fixed central-half crop")
        fig.tight_layout()
        filename=f"frame_{frame+1:03d}_central_half.png"
        fig.savefig(directory/filename,dpi=130)
        plt.close(fig)
        outputs.append(filename)
    html = "<!doctype html><meta charset='utf-8'><title>Matched volume gallery</title>"
    html += f"<h1>{escape(label)}</h1><p>Raw floating arrays drive all metrics. Display only is clipped to [0,255]. "
    html += f"One-based frame indices; zero-based spatial axis coordinates. Shared residual range ±{residual_scale:.8g}.</p>"
    for filename in outputs:
        html += f"<figure><img style='max-width:100%' src='{escape(filename)}'><figcaption>{escape(filename)}</figcaption></figure>"
    (directory/"index.html").write_text(html,encoding="utf-8")
    return outputs
