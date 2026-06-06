"""
Temporal Anomaly Detection for AI voice detection.

Analyzes timing patterns that distinguish AI from human speech:
- Breathing patterns
- Pause consistency
- Micro-timing variations
"""

import numpy as np
from scipy import signal

from app.utils.logger import get_logger

logger = get_logger(__name__)


class TemporalAnomalyDetector:
    """
    Detects temporal anomalies in speech that indicate AI generation.
    
    Analyzes breathing patterns, pause consistency, and rhythm variations.
    """

    def __init__(self, sample_rate: int = 16000):
        """Initialize detector."""
        self.sample_rate = sample_rate
        # Thresholds for anomaly detection
        self.silence_threshold = 0.02
        self.breathing_min_duration = 0.2  # seconds
        self.breathing_max_duration = 0.8  # seconds

    def analyze(self, audio_array: np.ndarray) -> dict:
        """
        Perform temporal anomaly analysis.

        Args:
            audio_array: Normalized audio samples (16kHz, mono)

        Returns:
            Dictionary with temporal analysis results
        """
        try:
            breathing = self._detect_breathing(audio_array)
            pauses = self._analyze_pause_patterns(audio_array)
            rhythm = self._analyze_rhythm(audio_array)

            # Calculate overall temporal anomaly score
            anomaly_score = self._calculate_anomaly_score(breathing, pauses, rhythm)

            return {
                "breathing": breathing,
                "pauses": pauses,
                "rhythm": rhythm,
                "anomalyScore": anomaly_score,
                "verdict": self._get_verdict(anomaly_score),
            }
        except Exception as e:
            logger.warning(f"Temporal analysis failed: {e}")
            return self._default_result()

    def _detect_breathing(self, audio: np.ndarray) -> dict:
        """
        Detect breathing sounds (short, low-frequency events in silence).
        """
        # Find silence regions
        envelope = np.abs(audio)
        
        # Smooth envelope
        window_size = int(0.05 * self.sample_rate)
        if window_size > 1:
            kernel = np.ones(window_size) / window_size
            envelope = np.convolve(envelope, kernel, mode='same')

        # Find low energy regions (potential breathing)
        threshold = np.max(envelope) * self.silence_threshold
        low_energy = envelope < threshold

        # Find segments
        changes = np.diff(low_energy.astype(int))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        # Match starts and ends
        if len(starts) == 0 or len(ends) == 0:
            return {
                "detected": False,
                "count": 0,
                "naturalness": 0.0,
            }

        # Ensure we have matching pairs
        if ends[0] < starts[0]:
            ends = ends[1:]
        if len(starts) > len(ends):
            starts = starts[:len(ends)]

        breathing_candidates = 0
        for start, end in zip(starts, ends):
            duration = (end - start) / self.sample_rate
            if self.breathing_min_duration <= duration <= self.breathing_max_duration:
                # Check for breathing-like characteristics in this segment
                segment = audio[start:end]
                if len(segment) > 0:
                    # Breathing has some energy, not pure silence
                    segment_energy = np.sqrt(np.mean(segment ** 2))
                    if segment_energy > 0.001:  # Not pure silence
                        breathing_candidates += 1

        # Calculate naturalness (humans typically breathe every 3-5 seconds)
        audio_duration = len(audio) / self.sample_rate
        expected_breaths = max(1, int(audio_duration / 4))  # Every ~4 seconds
        
        naturalness = min(1.0, breathing_candidates / expected_breaths)

        return {
            "detected": breathing_candidates > 0,
            "count": breathing_candidates,
            "naturalness": round(naturalness, 4),
        }

    def _analyze_pause_patterns(self, audio: np.ndarray) -> dict:
        """
        Analyze pause patterns for mechanical consistency and uniformity.
        """
        # Get envelope
        envelope = np.abs(audio)
        
        # Smooth envelope
        window_size = int(0.02 * self.sample_rate)
        if window_size > 1:
            kernel = np.ones(window_size) / window_size
            envelope = np.convolve(envelope, kernel, mode='same')

        # Find pauses (below threshold)
        threshold = np.max(envelope) * 0.1
        is_pause = envelope < threshold

        # Find pause segments
        changes = np.diff(is_pause.astype(int))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        if len(starts) < 2 or len(ends) < 2:
            return {
                "count": 0,
                "variance": 0.5,
                "mechanicalScore": 0.5,
            }

        # Calculate pause durations
        if ends[0] < starts[0]:
            ends = ends[1:]
        if len(starts) > len(ends):
            starts = starts[:len(ends)]

        pause_durations = []
        for start, end in zip(starts, ends):
            duration = (end - start) / self.sample_rate
            if 0.05 < duration < 2.0:  # Valid pause range
                pause_durations.append(duration)

        if len(pause_durations) < 2:
            return {
                "count": len(pause_durations),
                "variance": 0.5,
                "mechanicalScore": 0.5,
            }

        # Calculate variance
        pause_durations = np.array(pause_durations)
        mean_duration = np.mean(pause_durations)
        variance = np.var(pause_durations) / (mean_duration + 1e-10)

        # Low variance = mechanical (AI-like)
        # Normalize to 0-1 where 1 = very mechanical
        mechanical_score = max(0, 1 - variance * 5)

        return {
            "count": len(pause_durations),
            "variance": round(float(variance), 4),
            "mechanicalScore": round(mechanical_score, 4),
        }

    def _analyze_rhythm(self, audio: np.ndarray) -> dict:
        """
        Analyze speech rhythm consistency using energy autocorrelation.
        """
        # Compute short-time energy
        frame_size = int(0.025 * self.sample_rate)  # 25ms
        hop_size = int(0.010 * self.sample_rate)    # 10ms

        energies = []
        for i in range(0, len(audio) - frame_size, hop_size):
            frame = audio[i:i + frame_size]
            energy = np.sum(frame ** 2)
            energies.append(energy)

        if len(energies) < 10:
            return {
                "consistencyScore": 0.5,
                "unnaturalPatterns": False,
            }

        energies = np.array(energies)

        # Calculate autocorrelation to detect rhythm
        corr = np.correlate(energies, energies, mode='full')
        corr = corr[len(corr) // 2:]
        corr = corr / (corr[0] + 1e-10)

        # Find periodicity peaks
        peaks, _ = signal.find_peaks(corr, height=0.3, distance=5)

        # High peak consistency = mechanical rhythm
        if len(peaks) > 2:
            peak_heights = corr[peaks]
            peak_consistency = 1 - np.std(peak_heights) / (np.mean(peak_heights) + 1e-10)
        else:
            peak_consistency = 0.5

        # Energy variation - humans have more variation
        energy_cv = np.std(energies) / (np.mean(energies) + 1e-10)
        
        # Low CV = mechanical, high CV = natural
        consistency_score = max(0, min(1, 1 - energy_cv))

        return {
            "consistencyScore": round(consistency_score, 4),
            "unnaturalPatterns": consistency_score > 0.7,
        }

    def _calculate_anomaly_score(
        self,
        breathing: dict,
        pauses: dict,
        rhythm: dict,
    ) -> float:
        """Calculate overall anomaly score (0-1, higher = more AI-like)."""
        scores = []

        # No breathing = suspicious
        if not breathing["detected"]:
            scores.append(0.8)
        else:
            scores.append(1 - breathing["naturalness"])

        # Mechanical pauses = suspicious
        scores.append(pauses.get("mechanicalScore", 0.5))

        # High consistency = suspicious
        scores.append(rhythm.get("consistencyScore", 0.5))

        return round(float(np.mean(scores)), 4)

    def _get_verdict(self, anomaly_score: float) -> str:
        """Get human-readable verdict."""
        if anomaly_score >= 0.7:
            return "HIGH_ANOMALY"
        elif anomaly_score >= 0.5:
            return "MODERATE_ANOMALY"
        elif anomaly_score >= 0.3:
            return "LOW_ANOMALY"
        else:
            return "NATURAL"

    def _default_result(self) -> dict:
        """Return default result if analysis fails."""
        return {
            "breathing": {"detected": False, "count": 0, "naturalness": 0.5},
            "pauses": {"count": 0, "variance": 0.5, "mechanicalScore": 0.5},
            "rhythm": {"consistencyScore": 0.5, "unnaturalPatterns": False},
            "anomalyScore": 0.5,
            "verdict": "UNKNOWN",
        }

    def get_explanation_factors(self, analysis: dict, classification: str = None) -> list[str]:
        """Get human-readable factors from temporal analysis."""
        factors = []

        # If classified as AI, show AI indicators
        if classification == "AI_GENERATED":
            if not analysis["breathing"]["detected"]:
                factors.append("absence of natural breathing sounds")
            if analysis["pauses"]["mechanicalScore"] > 0.4:
                factors.append("mechanically consistent pause patterns")
            if analysis["rhythm"]["unnaturalPatterns"]:
                factors.append("unnaturally consistent speech rhythm")
            # If no strong indicators but still AI, don't add contradicting factors
            
        else:  # HUMAN classification
            if analysis["breathing"]["detected"]:
                factors.append("natural breathing patterns")
            if analysis["pauses"]["variance"] > 0.1:
                factors.append("natural pause variations")

        return factors

