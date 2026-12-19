
import numpy as np
import torch
import torch.nn


def get_features(waveform, Fs):

    waveform = np.asarray(waveform, dtype=np.float32)

    # Step 1: Pre-emphasis
    emphasized = np.append(
        waveform[0],
        waveform[1:] - 0.97 * waveform[:-1]
    )

    # Step 2: Calculate spectrogram
    frame_length = int(round(0.004 * Fs))
    frame_step = int(round(0.002 * Fs))

    frames = np.array([
        emphasized[i:i + frame_length]
        for i in range(0, len(emphasized) - frame_length + 1, frame_step)
    ])

    # Apply Hamming window
    frames = frames * np.hamming(frame_length)

    # FFT and keep non-aliased frequency half
    spectrum = np.fft.fft(frames, axis=1)
    spectrum = np.abs(spectrum[:, :frame_length // 2])

    features = spectrum.astype(np.float32)

    # Step 3: Voice Activity Detection
    vad_length = int(round(0.025 * Fs))
    vad_step = int(round(0.010 * Fs))

    vad_frames = np.array([
        waveform[i:i + vad_length]
        for i in range(0, len(waveform) - vad_length + 1, vad_step)
    ])

    energy = np.mean(vad_frames ** 2, axis=1)

    threshold = 0.1 * np.max(energy) if len(energy) else 0

    active = energy > threshold

    # Step 4: Give every non-silent segment a different label
    labels = np.zeros(len(active), dtype=np.int64)

    segment_number = 0
    inside_segment = False

    for i in range(len(active)):
        if active[i] and not inside_segment:
            segment_number += 1
            inside_segment = True

        elif not active[i]:
            inside_segment = False

        if active[i]:
            labels[i] = segment_number

    # Step 5: Repeat each label five times
    labels = np.repeat(labels, 5)

    # Match labels and feature frames
    if len(labels) < len(features):
        labels = np.pad(
            labels, (0, len(features) - len(labels)),
            mode='constant'
        )
    else:
        labels = labels[:len(features)]

    return features, labels


def train_neuralnet(features, labels, iterations):

    features = torch.tensor(features, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)

    nfeats = features.shape[1]
    nlabels = int(labels.max().item()) + 1

    # Sequential model: LayerNorm + Linear
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(nfeats),
        torch.nn.Linear(nfeats, nlabels)
    )

    # Cross Entropy loss
    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    lossvalues = np.zeros(iterations)

    # Training loop
    for i in range(iterations):

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        lossvalues[i] = loss.item()

    return model, lossvalues


def test_neuralnet(model, features):
    

    features = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(features)

        probabilities = torch.softmax(outputs, dim=1)

    return probabilities.detach().numpy()


