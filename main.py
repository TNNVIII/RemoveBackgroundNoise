import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import scipy.fftpack as fftpack
from scipy.signal import medfilt
#Bước 1: Lấy mẫu tín hiệu âm thanh
y, sr =librosa.load( 'sound.wav', sr=None)
#Bước 2: Phân tích phổ bằng STFT
s_full, phase = librosa.magphase(librosa.stft(y))
#Bước 3: Ước lượng nhiễu và tạo mặt nạ
noise_power = np.mean(s_full[:, :int(sr*0.1)], axis=1)

mask =s_full >= noise_power[:, None]

mask = mask.astype(float)
#làm mượn mặt nạ
mask = medfilt(mask, kernel_size=(1, 5))
#Áp dụng mặt nạ để làm sạch tín hiệu
s_clean = s_full * mask
#Biến đổi ngược (Inverse STFT) để tái tạo âm thanh sạch
y_clean = librosa.istft(s_clean * phase)

sf.write('clean.wav', y_clean, sr)
# Đảm bảo cùng độ dài 
min_len = min(len(y), len(y_clean))
y = y[:min_len]
y_clean = y_clean[:min_len]
n = len(y)

# Tính FFT
yf = fftpack.fft(y)            
yf_clean = fftpack.fft(y_clean)

xf = np.linspace(0, sr / 2, n // 2)

# Chuẩn hóa và vẽ
plt.figure(figsize=(12, 9))

plt.subplot(3, 1, 1)
plt.plot(xf, 2.0 / n * np.abs(yf[:n//2]))
plt.title('FFT of Original Audio')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude')
plt.grid(True, alpha=0.3)

plt.subplot(3, 1, 2)
plt.plot(xf, 2.0 / n * np.abs(yf_clean[:n//2]))
plt.title('FFT of Cleaned Audio')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude')
plt.grid(True, alpha=0.3)

plt.subplot(3, 1, 3)
diff = np.abs(yf[:n//2]) - np.abs(yf_clean[:n//2])
plt.plot(xf, 2.0 / n * diff, color='red')
plt.title('Difference Between Original and Cleaned Audio')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude Difference')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()