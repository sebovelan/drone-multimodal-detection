"""
Side-by-Side Visual Demo Video Exporter (`--save-demo-video results/demo.mp4`).

Renders a 10 FPS side-by-side presentation video:
  - Left panel:  RGB camera frame (or synthetic camera canvas) with YOLO bounding box & confidence
  - Right panel: Top-down world-frame LiDAR point cloud (colored by altitude Z) +
                 fused drone trajectory vs. 5Hz Leica MS60 ground truth

Encoder fallback chain:
  1. OpenCV `cv2.VideoWriter` (`mp4v`) when `opencv-python` is installed
  2. `ffmpeg` subprocess (`libx264`, `yuv420p`) when `ffmpeg` is on PATH
  3. Pure-Python standards-compliant ISO-BMFF `.mp4` (MJPEG via Pillow) with zero external binaries
"""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import struct
import subprocess
from typing import List, Optional, Sequence, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:
    cv2 = None

from src.data.calibration import CalibrationRegistry
from src.schemas.sensor_packet import SynchronizedSensorPacket
from src.schemas.state_output import TickDiagnostics, TrackState3D


def _iso_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _iso_full_box(box_type: bytes, version: int, flags: int, payload: bytes) -> bytes:
    header = struct.pack(">I", ((version & 0xFF) << 24) | (flags & 0xFFFFFF))
    return _iso_box(box_type, header + payload)


def _write_mjpeg_mp4(frames_rgb: Sequence[np.ndarray], output_path: Path, fps: float = 10.0) -> None:
    """
    Write a standards-compliant ISO-BMFF `.mp4` container with Motion-JPEG (`objectType=0x6C`)
    frames using only Pillow + Python stdlib (zero external binaries required).
    """
    from PIL import Image

    if not frames_rgb:
        raise ValueError("Cannot write video with zero frames.")

    height, width = frames_rgb[0].shape[:2]
    timescale = 1000
    frame_dur = max(1, int(round(timescale / max(fps, 1.0))))
    total_dur = frame_dur * len(frames_rgb)

    jpeg_chunks: List[bytes] = []
    for frame in frames_rgb:
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=85)
        jpeg_chunks.append(buf.getvalue())

    ftyp = _iso_box(b"ftyp", b"isom" + struct.pack(">I", 0x200) + b"isomiso2mp41")
    mdat_payload = b"".join(jpeg_chunks)
    mdat = _iso_box(b"mdat", mdat_payload)

    # Compute absolute byte offsets of each JPEG sample inside mdat
    first_chunk_offset = len(ftyp) + 8
    sample_sizes = [len(c) for c in jpeg_chunks]

    # ESDS descriptor declaring MJPEG stream (objectTypeIndication = 0x6C)
    esds_body = bytes(
        [
            0x03, 0x19, 0x00, 0x01, 0x00,
            0x04, 0x11, 0x6C, 0x15, 0x00, 0x00, 0x00,
            0x00, 0x0F, 0x42, 0x40, 0x00, 0x07, 0xA1, 0x20,
            0x05, 0x02, 0x00, 0x00,
            0x06, 0x01, 0x02,
        ]
    )
    esds = _iso_full_box(b"esds", 0, 0, esds_body)

    mp4v_entry = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + b"\x00" * 16
        + struct.pack(">HH", width, height)
        + struct.pack(">II", 0x00480000, 0x00480000)
        + struct.pack(">I", 0)
        + struct.pack(">H", 1)
        + b"\x00" * 32
        + struct.pack(">HH", 0x0018, 0xFFFF)
        + esds
    )
    stsd = _iso_full_box(b"stsd", 0, 0, struct.pack(">I", 1) + _iso_box(b"mp4v", mp4v_entry))
    stts = _iso_full_box(b"stts", 0, 0, struct.pack(">III", 1, len(sample_sizes), frame_dur))
    stsc = _iso_full_box(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, len(sample_sizes), 1))
    stsz = _iso_full_box(
        b"stsz",
        0,
        0,
        struct.pack(">II", 0, len(sample_sizes)) + b"".join(struct.pack(">I", sz) for sz in sample_sizes),
    )
    stco = _iso_full_box(b"stco", 0, 0, struct.pack(">II", 1, first_chunk_offset))
    stbl = _iso_box(b"stbl", stsd + stts + stsc + stsz + stco)

    url = _iso_full_box(b"url ", 0, 1, b"")
    dref = _iso_full_box(b"dref", 0, 0, struct.pack(">I", 1) + url)
    dinf = _iso_box(b"dinf", dref)
    vmhd = _iso_full_box(b"vmhd", 0, 1, b"\x00" * 8)
    minf = _iso_box(b"minf", vmhd + dinf + stbl)

    mdhd = _iso_full_box(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, timescale, total_dur, 0x55C4, 0))
    hdlr = _iso_full_box(b"hdlr", 0, 0, struct.pack(">I4sIII", 0, b"vide", 0, 0, 0) + b"VideoHandler\x00")
    mdia = _iso_box(b"mdia", mdhd + hdlr + minf)

    identity_matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    tkhd = _iso_full_box(
        b"tkhd",
        0,
        3,
        struct.pack(">IIIIIIHH", 0, 0, 1, 0, total_dur, 0, 0, 0)
        + struct.pack(">HHHH", 0, 0, 0, 0)
        + identity_matrix
        + struct.pack(">II", width << 16, height << 16),
    )
    trak = _iso_box(b"trak", tkhd + mdia)

    mvhd = _iso_full_box(
        b"mvhd",
        0,
        0,
        struct.pack(">IIII", 0, 0, timescale, total_dur)
        + struct.pack(">IH", 0x00010000, 0x0100)
        + b"\x00" * 10
        + identity_matrix
        + b"\x00" * 24
        + struct.pack(">I", 2),
    )
    moov = _iso_box(b"moov", mvhd + trak)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(ftyp + mdat + moov)


def _encode_frames(frames_rgb: Sequence[np.ndarray], output_path: Path, fps: float = 10.0) -> str:
    """Encode RGB uint8 frames to MP4 (or GIF) using best available backend."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_rgb[0].shape[:2]

    if output_path.suffix.lower() == ".gif":
        from PIL import Image

        imgs = [Image.fromarray(f) for f in frames_rgb]
        imgs[0].save(
            output_path,
            save_all=True,
            append_images=imgs[1:],
            duration=int(round(1000.0 / max(fps, 1.0))),
            loop=0,
        )
        return "pillow-gif"

    # 1. OpenCV VideoWriter (preferred when opencv-python is installed)
    if cv2 is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
        if writer.isOpened():
            try:
                for f in frames_rgb:
                    writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            if output_path.is_file() and output_path.stat().st_size > 0:
                return "opencv-mp4v"

    # 2. FFmpeg H.264 subprocess when available on PATH
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        proc = subprocess.run(
            cmd,
            input=b"".join(f.tobytes() for f in frames_rgb),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            return "ffmpeg-h264"

    # 3. Zero-dependency pure-Python ISO-BMFF MJPEG-in-MP4 fallback
    _write_mjpeg_mp4(frames_rgb, output_path, fps=fps)
    return "pure-python-mjpeg-mp4"


def export_demo_video(
    packets: Sequence[SynchronizedSensorPacket],
    states: Sequence[TrackState3D],
    diagnostics: Sequence[TickDiagnostics],
    gt_df: pd.DataFrame,
    registry: CalibrationRegistry,
    output_path: str | Path,
    model_label: str = "Strategy A: Bayesian Late Fusion (UKF)",
    fps: float = 10.0,
    max_frames: Optional[int] = None,
) -> Tuple[Path, str, int]:
    """
    Render and export a side-by-side presentation demo MP4 video.

    Returns:
        `(saved_path, encoder_backend_name, frame_count)`
    """
    n_total = min(len(packets), len(states), len(diagnostics))
    if max_frames is not None:
        n_total = min(n_total, int(max_frames))
    if n_total == 0:
        raise ValueError("No synchronized frames available to export demo video.")

    out_path = Path(output_path)
    t_gt = gt_df["t"].to_numpy(dtype=np.float64) if not gt_df.empty else np.empty(0)
    x_gt = gt_df["x"].to_numpy(dtype=np.float64) if not gt_df.empty else np.empty(0)
    y_gt = gt_df["y"].to_numpy(dtype=np.float64) if not gt_df.empty else np.empty(0)
    z_gt = gt_df["z"].to_numpy(dtype=np.float64) if not gt_df.empty else np.empty(0)

    # Compute consistent top-down plot limits across the full trajectory
    all_x = np.concatenate([x_gt, np.array([s.x for s in states[:n_total]])]) if len(x_gt) else np.array([s.x for s in states[:n_total]])
    all_y = np.concatenate([y_gt, np.array([s.y for s in states[:n_total]])]) if len(y_gt) else np.array([s.y for s in states[:n_total]])
    x_pad = max(3.0, 0.25 * float(np.ptp(all_x) if len(all_x) else 10.0))
    y_pad = max(3.0, 0.25 * float(np.ptp(all_y) if len(all_y) else 10.0))
    xlim = (min(float(np.min(all_x)) - x_pad, -12.5), max(float(np.max(all_x)) + x_pad, 12.5))
    ylim = (min(float(np.min(all_y)) - y_pad, -8.5), max(float(np.max(all_y)) + y_pad, 8.5))

    cam_w = registry.camera.width
    cam_h = registry.camera.height
    frames_rgb: List[np.ndarray] = []

    fig, (ax_rgb, ax_top) = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=100)
    fig.patch.set_facecolor("#111418")

    track_x: List[float] = []
    track_y: List[float] = []
    gt_trail_x: List[float] = []
    gt_trail_y: List[float] = []

    for i in range(n_total):
        pkt = packets[i]
        st = states[i]
        dg = diagnostics[i]

        ax_rgb.clear()
        ax_top.clear()

        # ---------------- LEFT PANEL: RGB Camera + YOLO Bounding Box ----------------
        ax_rgb.set_facecolor("#0b0f17")
        bbox = dg.rgb_bbox
        if bbox is None and pkt.has_rgb and pkt.rgb is not None:
            bbox = pkt.rgb.synthetic_left_bbox

        if pkt.has_rgb and pkt.rgb is not None and pkt.rgb.left_img is not None:
            img_bgr = pkt.rgb.left_img
            img_rgb = img_bgr[:, :, ::-1]
            ax_rgb.imshow(img_rgb)
            h_img, w_img = img_rgb.shape[:2]
            ax_rgb.set_xlim(0, w_img)
            ax_rgb.set_ylim(h_img, 0)
        else:
            # Clean synthetic camera viewport
            ax_rgb.set_xlim(0, cam_w)
            ax_rgb.set_ylim(cam_h, 0)
            ax_rgb.grid(True, color="#253042", linestyle=":", alpha=0.6)
            ax_rgb.axhline(cam_h / 2.0, color="#2c3a50", lw=0.8)
            ax_rgb.axvline(cam_w / 2.0, color="#2c3a50", lw=0.8)
            ax_rgb.text(
                16, cam_h - 18, "Synthetic Upward Stereo Left Camera Canvas",
                color="#7c8ea6", fontsize=8.5,
            )

        if bbox is not None:
            u, v, bw, bh, bconf = bbox
            rect = patches.Rectangle(
                (u - bw / 2.0, v - bh / 2.0),
                bw,
                bh,
                linewidth=2.2,
                edgecolor="#00e676",
                facecolor="none",
            )
            ax_rgb.add_patch(rect)
            ax_rgb.scatter([u], [v], color="#00e676", s=24, marker="+")
            ax_rgb.text(
                max(8.0, u - bw / 2.0),
                max(24.0, v - bh / 2.0 - 8.0),
                f"UAV {bconf*100:.1f}%",
                color="#0b0f17",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#00e676", edgecolor="none"),
            )
        else:
            ax_rgb.text(
                cam_w / 2.0, cam_h / 2.0,
                "RGB DETECTION DROPPED / COASTING",
                color="#ff7043", ha="center", va="center", fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#1f1414", edgecolor="#ff7043"),
            )

        mask_str = f"Mask [RGB:{int(pkt.has_rgb)} | LiDAR:{int(pkt.has_lidar)} | Radar:{int(pkt.has_radar)}]"
        ax_rgb.set_title(
            f"RGB Camera View  |  t = {st.t:5.1f} s  |  {mask_str}",
            color="#f0f4f8", fontsize=9.8, fontweight="bold", pad=8,
        )
        ax_rgb.tick_params(colors="#90a4ae", labelsize=7.5)

        # ---------------- RIGHT PANEL: Top-Down LiDAR + Fused Track vs Leica GT ----------------
        ax_top.set_facecolor("#0d121a")
        ax_top.set_xlim(*xlim)
        ax_top.set_ylim(*ylim)
        ax_top.grid(True, color="#253042", linestyle=":", alpha=0.6)

        if pkt.has_lidar and pkt.lidar_360 is not None and pkt.lidar_360.points is not None and len(pkt.lidar_360.points) > 0:
            pts_w = registry.lidar_to_world(pkt.lidar_360.points)
            finite_mask = np.isfinite(pts_w).all(axis=1)
            pts_w = pts_w[finite_mask]
            if len(pts_w) > 0:
                ax_top.scatter(
                    pts_w[:, 0], pts_w[:, 1],
                    c=np.clip(pts_w[:, 2], 0.0, 22.0),
                    cmap="viridis", vmin=0.0, vmax=22.0,
                    s=12, alpha=0.78, label="LiDAR 360 (colored by Z)",
                )

        if st.id >= 0:
            track_x.append(st.x)
            track_y.append(st.y)

        err_txt = ""
        if len(t_gt) > 0:
            gx = float(np.interp(st.t, t_gt, x_gt))
            gy = float(np.interp(st.t, t_gt, y_gt))
            gz = float(np.interp(st.t, t_gt, z_gt))
            gt_trail_x.append(gx)
            gt_trail_y.append(gy)
            ax_top.plot(gt_trail_x, gt_trail_y, color="#1b9e77", lw=2.0, label="Leica MS60 GT (5 Hz)")
            ax_top.scatter([gx], [gy], color="#1b9e77", s=70, marker="*", zorder=6)
            if st.id >= 0:
                err_3d = float(np.linalg.norm([st.x - gx, st.y - gy, st.z - gz]))
                err_txt = f" | 3D Err: {err_3d:.3f} m"

        if track_x:
            ax_top.plot(track_x, track_y, color="#ff9800", ls="--", lw=2.0, label=model_label)
            ax_top.scatter([st.x], [st.y], color="#ff9800", edgecolors="white", s=55, zorder=7)
            # Velocity vector arrow
            ax_top.arrow(
                st.x, st.y, st.vx * 0.4, st.vy * 0.4,
                head_width=0.35, head_length=0.4, fc="#40c4ff", ec="#40c4ff", zorder=7,
            )

        ax_top.set_title(
            f"Top-Down LiDAR + 3D Track  |  Z={st.z:4.1f}m | Conf={st.conf:.2f}{err_txt}",
            color="#f0f4f8", fontsize=9.8, fontweight="bold", pad=8,
        )
        ax_top.set_xlabel("World X [m] (East)", color="#b0bec5", fontsize=8.5)
        ax_top.set_ylabel("World Y [m] (North)", color="#b0bec5", fontsize=8.5)
        ax_top.tick_params(colors="#90a4ae", labelsize=7.5)
        ax_top.legend(loc="upper left", fontsize=7.5, facecolor="#151c28", edgecolor="#334155", labelcolor="#e2e8f0")

        fig.tight_layout(pad=1.2)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        frames_rgb.append(buf[:, :, :3].copy())

    plt.close(fig)
    backend = _encode_frames(frames_rgb, out_path, fps=fps)
    return out_path, backend, len(frames_rgb)
