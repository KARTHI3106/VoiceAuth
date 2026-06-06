"""
Voice detector service.

Orchestrates the complete detection pipeline:
- Audio signal processing
- Forensic and temporal analysis
- ML inference
- Risk scoring and explanation generation
"""

import time

from app.config import get_settings
from app.ml.inference import InferenceEngine
from app.ml.model_loader import ModelLoader
from app.ml.preprocessing import AudioPreprocessor
from app.models.enums import Classification
from app.models.enums import SupportedLanguage
from app.models.response import VoiceDetectionResponse
from app.services.audio_forensics import AudioForensicsAnalyzer
from app.services.audio_processor import AudioProcessor
from app.services.explainability import ExplainabilityService
from app.services.score_calculators import AudioQualityScorer
from app.services.score_calculators import RiskScoreCalculator
from app.services.temporal_detector import TemporalAnomalyDetector
from app.utils.exceptions import ModelNotLoadedError
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VoiceDetector:
    """
    Main voice detection service.
    
    Coordinates the multi-stage pipeline including signal processing,
    ML inference, and heuristic analysis.
    """

    def __init__(self, model_loader: ModelLoader | None = None) -> None:
        """
        Initialize VoiceDetector.

        Args:
            model_loader: Optional ModelLoader instance (singleton used if not provided)
        """
        self.settings = get_settings()
        self.model_loader = model_loader or ModelLoader()
        self.audio_processor = AudioProcessor()
        self.explainability = ExplainabilityService()
        
        # Analysis components
        self.forensics = AudioForensicsAnalyzer()
        self.temporal = TemporalAnomalyDetector()
        
        # Scoring components
        self.risk_scorer = RiskScoreCalculator()
        self.quality_scorer = AudioQualityScorer()

        # Lazy-initialized components
        self._preprocessor: AudioPreprocessor | None = None
        self._inference_engine: InferenceEngine | None = None

    def _ensure_model_loaded(self) -> None:
        """Ensure model is loaded and components are initialized."""
        if not self.model_loader.is_loaded:
            raise ModelNotLoadedError(
                "Voice detection model not loaded",
                details={"model": self.settings.model_identifier},
            )

        # Initialize preprocessor and inference engine if needed
        if self._preprocessor is None or self._inference_engine is None:
            model, processor = self.model_loader.get_model()
            device = self.model_loader.device

            self._preprocessor = AudioPreprocessor(processor, device)
            self._inference_engine = InferenceEngine(model, processor, device)

    def _calibrate_confidence(
        self,
        raw_confidence: float,
        audio_metadata: dict,
        forensics_data: dict,
        temporal_data: dict,
    ) -> float:
        """
        Calibrate raw model confidence using audio metadata and forensic analysis.
        """
        calibrated = raw_confidence
        
        # Reduce confidence for very short audio
        duration = audio_metadata.get("duration_seconds", 5)
        if duration < 1.0:
            calibrated *= 0.8
        elif duration < 2.0:
            calibrated *= 0.9
        
        # Reduce confidence for low energy audio
        rms = audio_metadata.get("rms_energy", 0.1)
        if rms < 0.01:
            calibrated *= 0.85
        
        # Boost if forensics and temporal agree with classification
        ai_likelihood = forensics_data.get("ai_indicators", {}).get("combined_ai_likelihood", 0.5)
        temporal_anomaly = temporal_data.get("anomalyScore", 0.5)
        
        if abs(ai_likelihood - temporal_anomaly) < 0.2:
            calibrated *= 1.05
        
        return min(1.0, max(0.01, calibrated))

    async def detect(
        self,
        audio_base64: str,
        language: SupportedLanguage,
    ) -> VoiceDetectionResponse:
        """
        Detect whether a voice sample is AI-generated or human.

        Args:
            audio_base64: Base64-encoded MP3 audio
            language: Language of the audio content

        Returns:
            VoiceDetectionResponse with classification, explanation, and all analyses

        Raises:
            AudioDecodeError: If Base64 decoding fails
            AudioFormatError: If audio format is invalid
            AudioDurationError: If audio duration is out of bounds
            ModelNotLoadedError: If model is not loaded
            InferenceError: If inference fails
        """
        start_time = time.perf_counter()

        logger.info("Starting voice detection", language=language.value)

        # Ensure model is ready
        self._ensure_model_loaded()

        # Audio processing pipeline
        audio_array, audio_metadata = self.audio_processor.process_audio(audio_base64)
        audio_processing_time = (time.perf_counter() - start_time) * 1000

        # Run analysis components in parallel (conceptually)
        forensics_start = time.perf_counter()
        forensics_data = self.forensics.analyze(audio_array)
        forensics_time = (time.perf_counter() - forensics_start) * 1000

        temporal_start = time.perf_counter()
        temporal_data = self.temporal.analyze(audio_array)
        temporal_time = (time.perf_counter() - temporal_start) * 1000

        # Classification inference
        input_tensors = self._preprocessor.preprocess(audio_array)  # type: ignore
        
        inference_start = time.perf_counter()
        ml_classification, raw_confidence = self._inference_engine.predict(input_tensors)  # type: ignore
        inference_time = (time.perf_counter() - inference_start) * 1000

        # Classification logic (ML-based)
        explanation = ""
        classification = ml_classification
        confidence = raw_confidence


        # Calibrate confidence based on metadata
        duration = audio_metadata.get("duration_seconds", 5)
        if duration < 1.0:
            confidence *= 0.85
        elif duration < 2.0:
            confidence *= 0.92

        # Calculate auxiliary scores
        risk_score = self.risk_scorer.calculate(
            classification, confidence, forensics_data, temporal_data
        )
        quality_score = self.quality_scorer.calculate(audio_metadata, forensics_data)

        # Generate final explanation
        forensics_factors = self.forensics.get_explanation_factors(
            forensics_data, classification.value
        )
        temporal_factors = self.temporal.get_explanation_factors(
            temporal_data, classification.value
        )
        all_factors = forensics_factors + temporal_factors
        
        explanation = self._generate_enhanced_explanation(
            classification=classification,
            confidence=confidence,
            factors=all_factors,
        )

        # Calculate total processing time
        total_time_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "Voice detection complete",
            language=language.value,
            classification=classification.value,
            confidence=round(confidence, 4),
            risk_score=risk_score["score"],
            quality_score=quality_score["score"],
            total_time_ms=round(total_time_ms, 2),
        )

        # Build comprehensive response
        return VoiceDetectionResponse(
            status="success",
            language=language.value,
            classification=classification,
            confidenceScore=round(confidence, 4),
            explanation=explanation,
            # Risk Score (NEW)
            deepfakeRiskScore=risk_score,
            # Audio Quality (NEW)
            audioQuality=quality_score,
            # Audio Forensics
            audioForensics={
                "spectralCentroid": forensics_data["spectral"]["centroid_hz"],
                "pitchStability": forensics_data["pitch"]["pitch_stability"],
                "jitter": forensics_data["pitch"]["jitter"],
                "energyConsistency": forensics_data["energy"]["peak_consistency"],
                "silenceRatio": forensics_data["temporal"]["silence_ratio"],
                "aiLikelihood": forensics_data["ai_indicators"]["combined_ai_likelihood"],
            },
            # Temporal Analysis (NEW)
            temporalAnalysis={
                "breathingDetected": temporal_data["breathing"]["detected"],
                "breathingNaturalness": temporal_data["breathing"]["naturalness"],
                "pauseMechanicalScore": temporal_data["pauses"]["mechanicalScore"],
                "rhythmConsistency": temporal_data["rhythm"]["consistencyScore"],
                "anomalyScore": temporal_data["anomalyScore"],
                "verdict": temporal_data["verdict"],
            },
            # Performance Metrics
            performanceMetrics={
                "audioProcessingMs": round(audio_processing_time, 2),
                "forensicsAnalysisMs": round(forensics_time, 2),
                "temporalAnalysisMs": round(temporal_time, 2),
                "modelInferenceMs": round(inference_time, 2),
                "totalProcessingMs": round(total_time_ms, 2),
            },
        )

    def _generate_enhanced_explanation(
        self,
        classification: Classification,
        confidence: float,
        factors: list[str],
    ) -> str:
        """Generate explanation using forensics and temporal analysis."""
        # Confidence descriptor
        if confidence >= 0.85:
            descriptor = "Strong evidence of"
        elif confidence >= 0.70:
            descriptor = "Clear indicators of"
        elif confidence >= 0.55:
            descriptor = "Likely signs of"
        else:
            descriptor = "Possible characteristics of"

        # Classification target
        if classification == Classification.AI_GENERATED:
            target = "AI-generated speech"
        else:
            target = "human speech"

        # Use combined factors for explanation
        if factors:
            # Remove duplicates while preserving order
            unique_factors = list(dict.fromkeys(factors))[:3]  # Max 3 factors
            
            if len(unique_factors) == 1:
                factors_text = unique_factors[0]
            elif len(unique_factors) == 2:
                factors_text = f"{unique_factors[0]} and {unique_factors[1]}"
            else:
                factors_text = f"{', '.join(unique_factors[:-1])}, and {unique_factors[-1]}"
            
            explanation = f"{descriptor} {target}: {factors_text} detected"
        else:
            explanation = f"{descriptor} {target} based on comprehensive analysis"

        # Truncate if too long
        if len(explanation) > 245:
            explanation = explanation[:242] + "..."

        return explanation

    def detect_sync(
        self,
        audio_base64: str,
        language: SupportedLanguage,
    ) -> VoiceDetectionResponse:
        """
        Synchronous version of detect for testing.

        Args:
            audio_base64: Base64-encoded MP3 audio
            language: Language of the audio content

        Returns:
            VoiceDetectionResponse
        """
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.detect(audio_base64, language))
        finally:
            loop.close()

    def health_check(self) -> dict:
        """
        Get health status of the voice detector.

        Returns:
            Dictionary with health information
        """
        model_health = self.model_loader.health_check()

        return {
            "status": "healthy" if model_health["model_loaded"] else "unhealthy",
            "version": self.settings.APP_VERSION,
            "model_loaded": model_health["model_loaded"],
            "model_name": self.settings.model_identifier,
            "device": model_health["device"],
            "supported_languages": SupportedLanguage.values(),
            "features": [
                "audio_forensics",
                "temporal_anomaly_detection",
                "deepfake_risk_score",
                "audio_quality_score",
                "confidence_calibration",
                "performance_metrics",
            ],
        }

    async def warmup(self) -> None:
        """Run warmup inference to initialize CUDA kernels."""
        if self.model_loader.is_loaded:
            self.model_loader.warmup()
