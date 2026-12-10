import numpy as np

def VAD(waveform, Fs):

    frame_length = int(0.025 * Fs)
    frame_step = int(0.010 * Fs)

    energies = []

    for start in range(0, len(waveform) - frame_length + 1, frame_step):
        frame = waveform[start:start + frame_length]
        energy = np.mean(frame ** 2)
        energies.append(energy)

    if len(energies) == 0:
        return []

    threshold = 0.1 * max(energies)

    speech_frames = []

    for i, energy in enumerate(energies):
        if energy > threshold:
            start = i * frame_step
            end = start + frame_length
            speech_frames.append((start, end))

    if len(speech_frames) == 0:
        return []

    segments = []
    start = speech_frames[0][0]
    end = speech_frames[0][1]

    for s, e in speech_frames[1:]:
        if s <= end:
            end = max(end, e)
        else:
            segments.append(waveform[start:end])
            start = s
            end = e

    segments.append(waveform[start:end])

    return segments


def segments_to_models(segments, Fs):
    
    models = []

    frame_length = int(0.004 * Fs)
    frame_step = int(0.002 * Fs)

    for segment in segments:

        # Pre-emphasis
        emphasized = np.append(
            segment[0],
            segment[1:] - 0.97 * segment[:-1]
        )

        spectra = []

        for start in range(0, len(emphasized) - frame_length + 1, frame_step):

            frame = emphasized[start:start + frame_length]

            # Apply Hamming window
            frame = frame * np.hamming(frame_length)

            # Calculate FFT
            spectrum = np.fft.fft(frame)

            # Keep low-frequency half
            spectrum = spectrum[:frame_length // 2]

            # Convert to log spectrum
            log_spectrum = np.log(np.abs(spectrum) + 1e-10)

            spectra.append(log_spectrum)

        if len(spectra) > 0:
            model = np.mean(spectra, axis=0)
            models.append(model)

    return models


def recognize_speech(testspeech, Fs, models, labels):

    # Extract speech segments
    segments = VAD(testspeech, Fs)

    # Convert segments into models
    test_models = segments_to_models(segments, Fs)

    sims = np.zeros((len(models), len(test_models)))

    test_outputs = []

    for j, test_model in enumerate(test_models):

        for i, model in enumerate(models):

            # Cosine similarity
            numerator = np.dot(model, test_model)

            denominator = (
                np.linalg.norm(model) *
                np.linalg.norm(test_model)
            )

            if denominator > 0:
                sims[i, j] = numerator / denominator
            else:
                sims[i, j] = 0

        # Find the most similar model
        best_match = np.argmax(sims[:, j])

        test_outputs.append(labels[best_match])

    return sims, test_outputs