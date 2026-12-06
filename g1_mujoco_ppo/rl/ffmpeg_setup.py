"""Make mediapy find ffmpeg on a clean machine: use the binary shipped with imageio-ffmpeg when none is on PATH."""
import shutil

import mediapy

if shutil.which("ffmpeg") is None:
    try:
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass   # mediapy will ask for 'apt install ffmpeg' when a video is written
