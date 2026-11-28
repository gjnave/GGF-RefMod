"""Use a recording as the fixed audio stream in an H3 performance render."""
from fractions import Fraction


def read_excerpt(path, start, frames, rate):
    import av
    import numpy as np
    import torch

    first = round(start * rate)
    length = round(frames * rate / 24)
    chunks = []
    position = 0
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError('The recording has no audio stream.')
        resampler = av.AudioResampler(format='fltp', layout='stereo', rate=rate)
        decoded = container.decode(audio=0)
        for frame in decoded:
            # Use recording-relative sample counts, independent of source timestamps.
            frame.pts = None
            frame.time_base = Fraction(1, frame.sample_rate)
            for output in resampler.resample(frame):
                end = position + output.samples
                if end > first:
                    chunks.append(output.to_ndarray()[:, max(0, first-position):first+length-position])
                position = end
            if position >= first + length:
                break
        else:
            for output in resampler.resample(None):
                end = position + output.samples
                if end > first:
                    chunks.append(output.to_ndarray()[:, max(0, first-position):first+length-position])
                position = end
    if not chunks:
        raise ValueError('The audio start is past the end of the recording.')
    return torch.from_numpy(np.concatenate(chunks,axis=1)[:,:length]).unsqueeze(0)


def lock_track(latent, vae, path, start, output_frames, sample_frames):
    import torch
    import torch.nn.functional as functional
    from comfy.nested_tensor import NestedTensor

    picture, template = latent['samples'].unbind()
    rate = int(getattr(vae,'audio_sample_rate',32000))
    waveform = read_excerpt(path,start,output_frames,rate)
    export_length = round(output_frames * rate / 24)
    waveform = functional.pad(waveform,(0,export_length-waveform.shape[-1]))
    fitted = functional.pad(waveform,(0,max(0,round(sample_frames*rate/24)-export_length)))
    encoded = vae.encode(fitted.movedim(1,-1)).to(template)
    target = template.shape[-1]
    if encoded.shape[-1] < target:
        count = target - encoded.shape[-1]
        encoded = torch.cat((encoded,encoded[...,-1:].expand(*encoded.shape[:-1],count)),dim=-1)
    encoded = encoded[...,:target]
    locked = dict(latent,samples=NestedTensor((picture,encoded)),
                  noise_mask=NestedTensor((torch.ones_like(picture),torch.zeros_like(encoded))))
    return locked,{'waveform':waveform,'sample_rate':rate}
