#!/usr/bin/env python3
"""
Real-Time Parkinson's Detection System for Raspberry Pi  --  MULTI-ENCODER
==========================================================================
Runs the four fusion/attention encoders one-by-one on streaming sensor data
with sliding-window inference, and measures per-model latency + power draw.

Encoders (all share the same backbone width/depth; they differ ONLY in how the
two wrists are fused, so the pipeline below is identical for every one):

    cross_attn       cross-attention + self-attention, dual stream, concat pool
                     ("cross attention" - the paper's model)
    self_concat      SELF-attention per wrist, dual stream, concat pool
                     ("self attention")
    self_interleave  single stream, L|R concatenated along TIME (2*T tokens)
                     + learned modality embedding, plain self-attention
                     ("time interleave")
    single_wrist     single stream, LEFT wrist only, self-attention
                     ("single wrist"  == ablation mode `left_only`)

Preprocessing pipeline -- mirrors scripts/base_model.py training EXACTLY:
    1. take first 6 channels, skip first 50 raw samples (0.5 s @ 100 Hz)
    2. downsample 100 -> 64 Hz via polyphase resampling  (resample_poly 16/25)
    3. band-pass filter 0.1-20 Hz at 64 Hz                (butter order 5, filtfilt)
    4. feed the (1, 256, 6) window to the model
NOTE: no input normalization is applied -- training confirmed it does not change
the outputs (and the base model's 'global' norm needs train-set stats that are
not available on-device), so the pipeline is left un-normalized on purpose.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import psutil
import os
import subprocess
from collections import deque
from datetime import datetime
from scipy.signal import butter, sosfilt, sosfilt_zi, filtfilt, resample_poly
from math import gcd
import math
import json
import glob

# ============================================================================
# Model Architecture  (ported verbatim from scripts/base_model.py +
# scripts/ablation_fusion.py so state_dicts load with strict=True)
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, model_dim: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        timestep = x.size(1)
        return x + self.pe[:timestep, :].unsqueeze(0)


class FeedForward(nn.Module):
    def __init__(self, model_dim: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(model_dim, d_ff)
        self.linear2 = nn.Linear(d_ff, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.layer_norm(x + residual)
        return x


class CrossAttention(nn.Module):
    """Dual-stream: cross-attention (each wrist attends to the other) + self-attention."""

    def __init__(self, model_dim: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attention_1to2 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attention_2to1 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attention_1 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attention_2 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_cross_1 = nn.LayerNorm(model_dim)
        self.norm_cross_2 = nn.LayerNorm(model_dim)
        self.norm_self_1 = nn.LayerNorm(model_dim)
        self.norm_self_2 = nn.LayerNorm(model_dim)

        self.feed_forward_1 = FeedForward(model_dim, d_ff, dropout)
        self.feed_forward_2 = FeedForward(model_dim, d_ff, dropout)

    def forward(self, channel_1, channel_2):
        c1_cross, _ = self.cross_attention_1to2(query=channel_1, key=channel_2, value=channel_2)
        channel_1_cross = self.norm_cross_1(channel_1 + c1_cross)

        c2_cross, _ = self.cross_attention_2to1(query=channel_2, key=channel_1, value=channel_1)
        channel_2_cross = self.norm_cross_2(channel_2 + c2_cross)

        c1_self, _ = self.self_attention_1(query=channel_1_cross, key=channel_1_cross, value=channel_1_cross)
        channel_1_self = self.norm_self_1(channel_1_cross + c1_self)

        c2_self, _ = self.self_attention_2(query=channel_2_cross, key=channel_2_cross, value=channel_2_cross)
        channel_2_self = self.norm_self_2(channel_2_cross + c2_self)

        return self.feed_forward_1(channel_1_self), self.feed_forward_2(channel_2_self)


class SelfAttentionBlock(nn.Module):
    """Standard transformer encoder layer: self-attention + FFN."""

    def __init__(self, model_dim, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(model_dim)
        self.ff = FeedForward(model_dim, d_ff, dropout)

    def forward(self, x):
        a, _ = self.attn(query=x, key=x, value=x)
        x = self.norm(x + a)
        return self.ff(x)


ALL_MODES = ["cross_attn", "self_concat", "self_interleave", "left_only", "right_only"]


class AblationModel(nn.Module):
    """One model, five fusion modes. forward(left, right) -> (logits_hc_vs_pd, logits_pd_vs_dd).

    Identical to scripts/ablation_fusion.AblationModel so the trained checkpoints
    load with strict=True. `single_wrist` in the registry maps to mode `left_only`.
    """

    def __init__(self, mode="cross_attn", input_dim=6, model_dim=64, num_heads=8,
                 num_layers=3, d_ff=256, dropout=0.2, timestep=256):
        super().__init__()
        assert mode in ALL_MODES, f"unknown mode {mode}"
        self.mode = mode
        self.model_dim = model_dim

        self.left_projection = nn.Linear(input_dim, model_dim)
        self.right_projection = nn.Linear(input_dim, model_dim)

        # interleave spans 2*T positions; every other mode spans T
        pe_len = timestep * 2 if mode == "self_interleave" else timestep
        self.positional_encoding = PositionalEncoding(model_dim, max_len=pe_len)

        if mode == "self_interleave":
            self.modality_emb = nn.Parameter(torch.zeros(2, model_dim))

        if mode == "cross_attn":
            self.layers = nn.ModuleList([
                CrossAttention(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)
            ])
            fusion_dim = model_dim * 2
        elif mode == "self_concat":
            self.left_layers = nn.ModuleList([
                SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)
            ])
            self.right_layers = nn.ModuleList([
                SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)
            ])
            fusion_dim = model_dim * 2
        else:  # self_interleave, left_only, right_only -> one self-attention stream
            self.layers = nn.ModuleList([
                SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)
            ])
            fusion_dim = model_dim

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        self.head_hc_vs_pd = nn.Sequential(
            nn.Linear(fusion_dim, model_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(model_dim, 2),
        )
        self.head_pd_vs_dd = nn.Sequential(
            nn.Linear(fusion_dim, model_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(model_dim, 2),
        )

    def _pool(self, seq):
        return self.global_pool(seq.transpose(1, 2)).squeeze(-1)

    def get_features(self, left_wrist, right_wrist):
        if self.mode == "cross_attn":
            l = self.dropout(self.positional_encoding(self.left_projection(left_wrist)))
            r = self.dropout(self.positional_encoding(self.right_projection(right_wrist)))
            for layer in self.layers:
                l, r = layer(l, r)
            return torch.cat([self._pool(l), self._pool(r)], dim=1)

        if self.mode == "self_concat":
            l = self.dropout(self.positional_encoding(self.left_projection(left_wrist)))
            r = self.dropout(self.positional_encoding(self.right_projection(right_wrist)))
            for layer in self.left_layers:
                l = layer(l)
            for layer in self.right_layers:
                r = layer(r)
            return torch.cat([self._pool(l), self._pool(r)], dim=1)

        if self.mode == "self_interleave":
            l = self.positional_encoding(self.left_projection(left_wrist)) + self.modality_emb[0]
            r = self.positional_encoding(self.right_projection(right_wrist)) + self.modality_emb[1]
            x = self.dropout(torch.cat([l, r], dim=1))  # (B, 2T, D)
            for layer in self.layers:
                x = layer(x)
            return self._pool(x)

        # left_only / right_only
        wrist = left_wrist if self.mode == "left_only" else right_wrist
        proj = self.left_projection if self.mode == "left_only" else self.right_projection
        x = self.dropout(self.positional_encoding(proj(wrist)))
        for layer in self.layers:
            x = layer(x)
        return self._pool(x)

    def forward(self, left_wrist, right_wrist, device=None):
        feats = self.get_features(left_wrist, right_wrist)
        return self.head_hc_vs_pd(feats), self.head_pd_vs_dd(feats)


# ============================================================================
# Encoder registry  --  one representative checkpoint per encoder
# (best cross-validation fold; all share the arch below)
# ============================================================================

SHARED_ARCH = dict(input_dim=6, model_dim=64, num_heads=8, num_layers=3,
                   d_ff=256, dropout=0.2, timestep=256)

MODEL_REGISTRY = [
    {"name": "cross_attn",      "label": "Cross Attention",  "mode": "cross_attn",      "file": "cross_attn.pth"},
    {"name": "self_concat",     "label": "Self Attention",   "mode": "self_concat",     "file": "self_concat.pth"},
    {"name": "self_interleave", "label": "Time Interleave",  "mode": "self_interleave", "file": "self_interleave.pth"},
    {"name": "single_wrist",    "label": "Single Wrist",     "mode": "left_only",       "file": "single_wrist.pth"},
]


# ============================================================================
# Power Monitoring
# ============================================================================

class PowerMonitor:
    """Monitor power consumption metrics on Raspberry Pi"""

    def __init__(self):
        self.is_raspberry_pi = self._check_raspberry_pi()
        self.monitoring = False
        self.measurements = []

    def _check_raspberry_pi(self):
        try:
            with open('/proc/device-tree/model', 'r') as f:
                return 'Raspberry Pi' in f.read()
        except:
            return False

    def _get_cpu_temp(self):
        try:
            if self.is_raspberry_pi:
                with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
                    return float(f.read().strip()) / 1000.0
            else:
                temps = psutil.sensors_temperatures()
                if temps:
                    for name, entries in temps.items():
                        if entries:
                            return entries[0].current
        except:
            pass
        return None

    def _get_cpu_voltage(self):
        if not self.is_raspberry_pi:
            return None
        try:
            result = subprocess.run(['vcgencmd', 'measure_volts', 'core'],
                                    capture_output=True, text=True, timeout=1)
            if result.returncode == 0:
                voltage_str = result.stdout.strip()
                return float(voltage_str.split('=')[1].replace('V', ''))
        except:
            pass
        return None

    def _get_cpu_freq(self):
        try:
            freq = psutil.cpu_freq()
            if freq:
                return freq.current
        except:
            pass
        return None

    def get_metrics(self):
        return {
            'timestamp': time.time(),
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'cpu_temp': self._get_cpu_temp(),
            'cpu_voltage': self._get_cpu_voltage(),
            'cpu_freq_mhz': self._get_cpu_freq(),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_mb': psutil.virtual_memory().used / (1024 * 1024)
        }

    def start_monitoring(self):
        self.monitoring = True
        self.measurements = []

    def record_measurement(self):
        if self.monitoring:
            metrics = self.get_metrics()
            self.measurements.append(metrics)
            return metrics
        return None

    def stop_monitoring(self):
        self.monitoring = False
        if not self.measurements:
            return None

        stats = {
            'num_measurements': len(self.measurements),
            'duration_seconds': self.measurements[-1]['timestamp'] - self.measurements[0]['timestamp']
        }
        for key in ['cpu_percent', 'cpu_temp', 'cpu_voltage', 'cpu_freq_mhz', 'memory_percent', 'memory_mb']:
            values = [m[key] for m in self.measurements if m[key] is not None]
            if values:
                stats[f'{key}_avg'] = float(np.mean(values))
                stats[f'{key}_max'] = float(np.max(values))
                stats[f'{key}_min'] = float(np.min(values))

        if stats.get('cpu_voltage_avg') and stats.get('cpu_percent_avg'):
            base_current = 0.5
            load_current = (stats['cpu_percent_avg'] / 100.0) * 1.5
            total_current = base_current + load_current
            estimated_power_watts = stats['cpu_voltage_avg'] * total_current
            stats['estimated_power_watts'] = estimated_power_watts
            stats['estimated_energy_joules'] = estimated_power_watts * stats['duration_seconds']

        return stats


# ============================================================================
# Preprocessing Functions (must match scripts/base_model.py training EXACTLY)
# ============================================================================

def downsample(data, original_freq=100, target_freq=64):
    """Polyphase resampling 100 -> 64 Hz -- identical to base_model.downsample."""
    g = gcd(original_freq, target_freq)
    up = target_freq // g
    down = original_freq // g
    return resample_poly(data, up, down, axis=0)


def bandpass_filter(signal_data, original_freq=64, upper_bound=20, lower_bound=0.1):
    """Band-pass filter -- identical to base_model.bandpass_filter (order 5, filtfilt)."""
    nyquist = 0.5 * original_freq
    low = lower_bound / nyquist
    high = upper_bound / nyquist
    b, a = butter(5, [low, high], btype='band')
    return filtfilt(b, a, signal_data, axis=0)


# ============================================================================
# Sliding Window Buffer
# ============================================================================

class SlidingWindowBuffer:
    """Circular buffer of raw 100 Hz samples. Window size is in raw samples
    (400 @ 100 Hz = 4 s); downsample+filter happen at inference time."""

    def __init__(self, raw_window_size=400, n_channels=6, overlap=0.5):
        self.raw_window_size = raw_window_size
        self.n_channels = n_channels
        self.overlap = overlap
        self.step_size = int(raw_window_size * (1 - overlap))
        self.buffer = deque(maxlen=raw_window_size)
        self.sample_count = 0

    def add_sample(self, sample):
        self.buffer.append(sample)
        self.sample_count += 1

    def is_ready(self):
        return len(self.buffer) >= self.raw_window_size

    def should_infer(self):
        if not self.is_ready():
            return False
        return (self.sample_count - self.raw_window_size) % self.step_size == 0

    def get_window(self):
        if not self.is_ready():
            return None
        return np.array(list(self.buffer))

    def reset(self):
        self.buffer.clear()
        self.sample_count = 0


# ============================================================================
# Real-Time Inference Engine
# ============================================================================

class RealtimeInferenceEngine:
    """Real-time inference on streaming sensor data.

    Pipeline (matches training exactly):
        1. Buffer raw 100 Hz samples (400 per window = 4 seconds)
        2. Downsample 100->64 Hz via polyphase resampling -> 256 samples
        3. Band-pass filter (0.1-20 Hz at 64 Hz)
        4. Feed (1, 256, 6) tensor to model  (NO normalization -- see module docstring)
    """

    def __init__(self, model, device='cpu', window_size=256, overlap=0.5,
                 apply_filter=True, input_fs=100, target_fs=64, power_monitor=None):
        self.model = model
        self.device = device
        self.window_size = window_size          # 256 samples at 64 Hz
        self.overlap = overlap
        self.apply_filter = apply_filter
        self.input_fs = input_fs
        self.target_fs = target_fs
        self.power_monitor = power_monitor

        # Raw window: how many 100 Hz samples equal one 4-second window
        self.raw_window_size = int(window_size * input_fs / target_fs)  # 256 * 100/64 = 400

        self.left_buffer = SlidingWindowBuffer(self.raw_window_size, 6, overlap)
        self.right_buffer = SlidingWindowBuffer(self.raw_window_size, 6, overlap)

        self.inference_count = 0
        self.total_inference_time = 0
        self.last_prediction = None
        self.prediction_history = deque(maxlen=10)

        self._warmup()

    def _warmup(self):
        print("Warming up model...")
        dummy_left = torch.randn(1, self.window_size, 6).to(self.device)
        dummy_right = torch.randn(1, self.window_size, 6).to(self.device)
        with torch.no_grad():
            for _ in range(5):
                _ = self.model(dummy_left, dummy_right, self.device)
        print(f"Model ready! (raw buffer: {self.raw_window_size} samples @ {self.input_fs}Hz "
              f"-> {self.window_size} samples @ {self.target_fs}Hz)")

    def _preprocess_window(self, raw_window):
        """Downsample + band-pass a raw 100 Hz window -> 256 samples at 64 Hz.
        Matches base_model.py: resample_poly(16, 25) then bandpass_filter(0.1-20 Hz)."""
        downsampled = downsample(raw_window, original_freq=self.input_fs, target_freq=self.target_fs)

        if self.apply_filter:
            downsampled = bandpass_filter(downsampled, original_freq=self.target_fs)

        # Ensure exactly window_size samples (handle minor rounding from resampling)
        if len(downsampled) > self.window_size:
            downsampled = downsampled[:self.window_size]
        elif len(downsampled) < self.window_size:
            pad = np.zeros((self.window_size - len(downsampled), downsampled.shape[1]))
            downsampled = np.vstack([downsampled, pad])

        return np.ascontiguousarray(downsampled)

    def process_sample(self, left_sample, right_sample):
        self.left_buffer.add_sample(left_sample)
        self.right_buffer.add_sample(right_sample)
        if self.left_buffer.should_infer() and self.right_buffer.should_infer():
            return self._run_inference()
        return None

    def _run_inference(self):
        left_raw = self.left_buffer.get_window()
        right_raw = self.right_buffer.get_window()
        if left_raw is None or right_raw is None:
            return None

        left_processed = self._preprocess_window(left_raw)
        right_processed = self._preprocess_window(right_raw)

        left_tensor = torch.FloatTensor(left_processed).unsqueeze(0).to(self.device)
        right_tensor = torch.FloatTensor(right_processed).unsqueeze(0).to(self.device)

        if self.power_monitor:
            self.power_monitor.record_measurement()

        start_time = time.time()
        with torch.no_grad():
            hc_pd_logits, pd_dd_logits = self.model(left_tensor, right_tensor, self.device)
            hc_pd_probs = F.softmax(hc_pd_logits, dim=1)
            pd_dd_probs = F.softmax(pd_dd_logits, dim=1)
            hc_pd_pred = torch.argmax(hc_pd_probs, dim=1).item()
            pd_dd_pred = torch.argmax(pd_dd_probs, dim=1).item()
            hc_pd_conf = hc_pd_probs.max(dim=1)[0].item()
            pd_dd_conf = pd_dd_probs.max(dim=1)[0].item()
        inference_time = time.time() - start_time

        if self.power_monitor:
            self.power_monitor.record_measurement()

        self.inference_count += 1
        self.total_inference_time += inference_time

        prediction = {
            'timestamp': datetime.now(),
            'inference_num': self.inference_count,
            'hc_vs_pd': {
                'prediction': 'Healthy' if hc_pd_pred == 0 else 'Parkinsons',
                'confidence': hc_pd_conf * 100,
                'probs': hc_pd_probs.cpu().numpy()[0]
            },
            'pd_vs_dd': {
                'prediction': 'Parkinsons' if pd_dd_pred == 0 else 'Other Disorder',
                'confidence': pd_dd_conf * 100,
                'probs': pd_dd_probs.cpu().numpy()[0]
            },
            'performance': {
                'inference_time_ms': inference_time * 1000,
                'avg_inference_time_ms': (self.total_inference_time / self.inference_count) * 1000,
                'buffer_size': len(self.left_buffer.buffer)
            }
        }

        self.last_prediction = prediction
        self.prediction_history.append(prediction)
        return prediction

    def get_stats(self):
        avg_time = 0
        if self.inference_count > 0:
            avg_time = (self.total_inference_time / self.inference_count * 1000)
        return {
            'total_inferences': self.inference_count,
            'avg_inference_time_ms': avg_time,
            'buffer_fill_left': len(self.left_buffer.buffer),
            'buffer_fill_right': len(self.right_buffer.buffer),
            'last_prediction': self.last_prediction
        }

    def reset(self):
        self.left_buffer.reset()
        self.right_buffer.reset()


# ============================================================================
# Sensor Data Simulator
# ============================================================================

class SensorDataSimulator:
    """Simulates streaming sensor data from pre-recorded files.

    Mirrors training file handling: first 6 channels, skip first 50 samples."""

    def __init__(self, left_data_path, right_data_path, sample_rate=100,
                 real_time=True, skip_samples=50):
        self.left_data = np.loadtxt(left_data_path, delimiter=",")
        self.right_data = np.loadtxt(right_data_path, delimiter=",")

        self.left_data = self.left_data[:, :6]
        self.right_data = self.right_data[:, :6]

        if skip_samples > 0:
            self.left_data = self.left_data[skip_samples:, :]
            self.right_data = self.right_data[skip_samples:, :]

        self.sample_rate = sample_rate
        self.real_time = real_time
        self.sample_interval = 1.0 / sample_rate
        self.current_index = 0
        self.total_samples = min(len(self.left_data), len(self.right_data))
        print(f"  Loaded {self.total_samples} samples at {sample_rate}Hz")

    def get_next_sample(self):
        if self.current_index >= self.total_samples:
            return None, None
        left_sample = self.left_data[self.current_index]
        right_sample = self.right_data[self.current_index]
        self.current_index += 1
        if self.real_time:
            time.sleep(self.sample_interval)
        return left_sample, right_sample

    def has_data(self):
        return self.current_index < self.total_samples

    def reset(self):
        self.current_index = 0


# ============================================================================
# Detection System (one per encoder)
# ============================================================================

class RealtimeDetectionSystem:
    """Complete real-time detection system for a single encoder."""

    def __init__(self, model_path, mode, arch=None, device='cpu', window_size=256,
                 overlap=0.5, apply_filter=True, input_fs=100, target_fs=64, verbose=True):
        self.device = device
        self.verbose = verbose
        self.input_fs = input_fs
        self.target_fs = target_fs
        self.mode = mode
        self.arch = dict(arch or SHARED_ARCH)

        self.model = self._load_model(model_path)
        self.power_monitor = PowerMonitor()

        self.engine = RealtimeInferenceEngine(
            model=self.model, device=device, window_size=window_size, overlap=overlap,
            apply_filter=apply_filter, input_fs=input_fs, target_fs=target_fs,
            power_monitor=self.power_monitor,
        )

        self.all_predictions = []
        self.start_time = None

    def _load_model(self, model_path):
        """Build the AblationModel for this encoder's mode and load its weights.

        Handles BOTH checkpoint layouts found in this project:
          * raw state_dict            (results-ablation/<mode>/checkpoints/foldN.pth)
          * {'model_state_dict', 'config', ...} wrapper (results-base/.../*.pth)
        """
        if self.verbose:
            print(f"Loading '{self.mode}' encoder from {os.path.basename(model_path)}...")

        checkpoint = torch.load(model_path, map_location=self.device)

        arch = dict(self.arch)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            cfg = checkpoint.get('config', {}) or {}
            for k in ('input_dim', 'model_dim', 'num_heads', 'num_layers', 'd_ff', 'dropout', 'timestep'):
                if k in cfg:
                    arch[k] = cfg[k]
        else:
            state_dict = checkpoint  # raw state_dict

        model = AblationModel(mode=self.mode, **arch)
        model.load_state_dict(state_dict, strict=True)  # strict -> fail loudly on arch mismatch
        model.eval()
        model.to(self.device)

        if self.verbose:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  Loaded OK  ({n_params:,} params, arch={arch})")
        return model

    def process_stream(self, data_source, task_name="Unknown"):
        if self.verbose:
            print(f"\n{'='*80}\nTASK: {task_name}\n{'='*80}")

        self.start_time = time.time()
        self.power_monitor.start_monitoring()
        sample_count = 0

        try:
            while data_source.has_data():
                left_sample, right_sample = data_source.get_next_sample()
                if left_sample is None or right_sample is None:
                    break
                sample_count += 1
                if sample_count % 50 == 0:
                    self.power_monitor.record_measurement()
                prediction = self.engine.process_sample(left_sample, right_sample)
                if prediction is not None:
                    self.all_predictions.append(prediction)
                    if self.verbose:
                        self._display_prediction(prediction)
        except KeyboardInterrupt:
            print("\n\nStopped by user")

        power_stats = self.power_monitor.stop_monitoring()
        task_results = self._generate_task_results(sample_count, power_stats, task_name)
        self.save_task_results(task_results)
        if self.verbose:
            self._display_task_summary(task_results)

        # Reset for next task
        self.engine.reset()
        self.all_predictions = []
        return task_results

    def _display_prediction(self, prediction):
        ts = prediction['timestamp'].strftime('%H:%M:%S.%f')[:-3]
        inf_num = prediction['inference_num']
        hc_pd = prediction['hc_vs_pd']
        perf = prediction['performance']
        print(f"[{ts}] Inference #{inf_num}: {hc_pd['prediction']:12s} "
              f"({hc_pd['confidence']:5.1f}%) | {perf['inference_time_ms']:.1f}ms")

    def _generate_task_results(self, sample_count, power_stats, task_name):
        stats = self.engine.get_stats()
        elapsed = time.time() - self.start_time
        return {
            'encoder': self.mode,
            'task_name': task_name,
            'total_samples': sample_count,
            'total_inferences': stats['total_inferences'],
            'duration_seconds': elapsed,
            'avg_sample_rate_hz': sample_count / elapsed if elapsed > 0 else 0,
            'timing': {
                'avg_inference_time_ms': stats['avg_inference_time_ms'],
                'total_inference_time_ms': self.engine.total_inference_time * 1000
            },
            'power': power_stats if power_stats else {},
            'detailed_predictions': [
                {
                    'timestamp': p['timestamp'].isoformat(),
                    'inference_num': p['inference_num'],
                    'hc_vs_pd_prediction': p['hc_vs_pd']['prediction'],
                    'hc_vs_pd_confidence': p['hc_vs_pd']['confidence'],
                    'hc_vs_pd_probs': p['hc_vs_pd']['probs'].tolist(),
                    'pd_vs_dd_prediction': p['pd_vs_dd']['prediction'],
                    'pd_vs_dd_confidence': p['pd_vs_dd']['confidence'],
                    'pd_vs_dd_probs': p['pd_vs_dd']['probs'].tolist(),
                    'inference_time_ms': p['performance']['inference_time_ms']
                }
                for p in self.all_predictions
            ],
            'detailed_power_measurements': [
                {
                    'timestamp': m['timestamp'], 'cpu_percent': m['cpu_percent'],
                    'cpu_temp': m['cpu_temp'], 'cpu_voltage': m['cpu_voltage'],
                    'cpu_freq_mhz': m['cpu_freq_mhz'], 'memory_percent': m['memory_percent'],
                    'memory_mb': m['memory_mb']
                }
                for m in self.power_monitor.measurements
            ]
        }

    def save_task_results(self, results, output_dir=None):
        if output_dir is None:
            output_dir = os.path.join("results", self.mode)
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, f"{results['task_name']}_results.json")
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        if self.verbose:
            print(f"Results saved to: {filepath}")

    def _display_task_summary(self, results):
        print(f"\n{'-'*80}")
        print(f"SUMMARY - {results['encoder']} / {results['task_name']}")
        print(f"{'-'*80}")
        print(f"Samples: {results['total_samples']} | Inferences: {results['total_inferences']} "
              f"| Avg latency: {results['timing']['avg_inference_time_ms']:.2f} ms "
              f"| Time: {results['duration_seconds']:.2f}s")


# ============================================================================
# Main Execution  --  run every encoder, one by one
# ============================================================================

def run_all_encoders(device='cpu', real_time=False, verbose=True):
    script_dir = os.path.dirname(os.path.abspath(__file__))

    left_files = sorted(glob.glob(os.path.join(script_dir, "*_LeftWrist.txt")))
    print("=" * 80)
    print("Real-Time Parkinson's Detection System - ALL ENCODERS, ALL TASKS")
    print("=" * 80)
    print(f"Device: {device} | tasks: {len(left_files)} | encoders: {len(MODEL_REGISTRY)}")

    overall = {}
    for spec in MODEL_REGISTRY:
        model_path = os.path.join(script_dir, spec["file"])
        if not os.path.exists(model_path):
            print(f"\n[skip] {spec['label']}: checkpoint not found ({spec['file']})")
            continue

        print("\n" + "#" * 80)
        print(f"# ENCODER: {spec['label']}  (mode={spec['mode']}, file={spec['file']})")
        print("#" * 80)

        system = RealtimeDetectionSystem(
            model_path=model_path, mode=spec["mode"], arch=SHARED_ARCH, device=device,
            window_size=256, overlap=0.5, apply_filter=True,
            input_fs=100, target_fs=64, verbose=verbose,
        )

        latencies = []
        for left_file in left_files:
            right_file = left_file.replace("_LeftWrist.txt", "_RightWrist.txt")
            if not os.path.exists(right_file):
                continue
            task_name = os.path.basename(left_file).replace("001_", "").replace("_LeftWrist.txt", "")
            simulator = SensorDataSimulator(
                left_data_path=left_file, right_data_path=right_file,
                sample_rate=100, real_time=real_time, skip_samples=50,
            )
            res = system.process_stream(simulator, task_name=task_name)
            if res['timing']['avg_inference_time_ms'] > 0:
                latencies.append(res['timing']['avg_inference_time_ms'])

        overall[spec["name"]] = {
            "label": spec["label"], "mode": spec["mode"],
            "avg_latency_ms": float(np.mean(latencies)) if latencies else float('nan'),
            "n_tasks": len(latencies),
        }

    # Cross-encoder latency comparison
    print("\n" + "=" * 80)
    print("ALL ENCODERS COMPLETE  -  average window latency per encoder")
    print("=" * 80)
    print(f"  {'encoder':<18}{'mode':<18}{'avg latency (ms)':>18}{'tasks':>8}")
    for name, o in overall.items():
        print(f"  {o['label']:<18}{o['mode']:<18}{o['avg_latency_ms']:>18.2f}{o['n_tasks']:>8}")

    with open(os.path.join(script_dir, "encoder_latency_summary.json"), "w") as f:
        json.dump(overall, f, indent=2)
    print(f"\n[saved] {os.path.join(script_dir, 'encoder_latency_summary.json')}")


if __name__ == "__main__":
    # real_time=False -> process as fast as possible (benchmarking).
    # Set real_time=True to simulate a live 100 Hz stream.
    run_all_encoders(device='cpu', real_time=False, verbose=True)
