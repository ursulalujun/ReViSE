from fractions import Fraction

import av
import numpy as np


def rgb_frames(path, first=0, count=None, fps=None):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        rate = fps or stream.average_rate
        if first:
            offset = int(Fraction(first, int(rate)) / stream.time_base)
            container.seek(offset, stream=stream, backward=True)
        current = first
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"No presentation timestamp in {path}")
            index = round(frame.pts * stream.time_base * rate)
            if index < current:
                continue
            if index != current:
                raise ValueError(f"Missing video frame {current} in {path}")
            yield frame.to_ndarray(format="rgb24")
            current += 1
            if count is not None and current == first + count:
                return
        if count is not None:
            raise ValueError(
                f"Expected {count} frames in {path}, got {current - first}"
            )


def write_lossless_video(path, frames, fps):
    import hashlib

    digest = hashlib.sha256()
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.pix_fmt = "bgr0"
        stream.codec_context.gop_size = 1
        stream.codec_context.thread_count = 1
        for index, rgb in enumerate(frames):
            if index == 0:
                stream.height, stream.width = rgb.shape[:2]
            digest.update(rgb.tobytes())
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, fps)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return digest.hexdigest()


def read_video_to_frames(path):
    return np.asarray(list(rgb_frames(path)))
