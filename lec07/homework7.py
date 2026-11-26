
import numpy as np

def major_chord(f, Fs):
    
    # Generate time values for 0.5 seconds
    t = np.arange(0, 0.5, 1/Fs)

    # Calculate the three frequencies
    f1 = f
    f2 = f * (2 ** (4/12))
    f3 = f * (2 ** (7/12))

    # Generate the three sine waves
    x1 = np.sin(2 * np.pi * f1 * t)
    x2 = np.sin(2 * np.pi * f2 * t)
    x3 = np.sin(2 * np.pi * f3 * t)

    # Combine the three notes
    x = x1 + x2 + x3

    return x


def dft_matrix(N):
    
    k = np.arange(N)
    n = np.arange(N)

    W = np.exp(-2j * np.pi * np.outer(k, n) / N)

    return W.astype(complex)


def spectral_analysis(x, Fs):
    
    N = len(x)

    # Calculate the DFT
    X = np.fft.fft(x)

    # Calculate the frequencies
    frequencies = np.fft.fftfreq(N, 1/Fs)

    # Get the positive frequency part
    positive = frequencies >= 0

    frequencies = frequencies[positive]
    magnitude = np.abs(X[positive])

    # Find the three strongest frequency peaks
    indices = np.argsort(magnitude)[-3:]

    # Get the frequencies and sort them
    loudest = np.sort(frequencies[indices])

    f1, f2, f3 = loudest

    return f1, f2, f3
