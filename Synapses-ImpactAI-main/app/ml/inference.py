"""
Inference engine for voice classification.

Handles model inference and result processing.
"""

import time
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from app.models.enums import Classification
from app.utils.constants import ID_TO_LABEL
from app.utils.exceptions import InferenceError
from app.utils.logger import get_logger

if TYPE_CHECKING:
    from transformers import Wav2Vec2ForSequenceClassification
    from transformers import Wav2Vec2Processor

logger = get_logger(__name__)


class InferenceEngine:
    """
    Inference engine for Wav2Vec2 voice classification.

    Handles running model inference and converting outputs
    to classification results.
    """

    def __init__(
        self,
        model: "Wav2Vec2ForSequenceClassification",
        processor: "Wav2Vec2Processor",
        device: str = "cpu",
    ) -> None:
        """
        Initialize InferenceEngine.

        Args:
            model: Loaded Wav2Vec2ForSequenceClassification model
            processor: Wav2Vec2Processor for preprocessing
            device: Device to run inference on
        """
        self.model = model
        self.processor = processor
        self.device = device

    def predict(
        self,
        input_tensors: dict[str, torch.Tensor],
    ) -> tuple[Classification, float]:
        """
        Run inference and return classification result.

        Args:
            input_tensors: Preprocessed input tensors with input_values

        Returns:
            Tuple of (Classification, confidence_score)

        Raises:
            InferenceError: If inference fails
        """
        try:
            start_time = time.perf_counter()

            # Ensure model is in eval mode
            self.model.eval()

            # Run inference without gradient computation
            with torch.no_grad():
                outputs = self.model(**input_tensors)

            # Get logits
            logits = outputs.logits

            # Apply softmax to get probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Get predicted class and confidence
            confidence, predicted_class = torch.max(probabilities, dim=-1)

            # Convert to Python types
            predicted_class_id = predicted_class.item()
            confidence_score = confidence.item()

            # Get label from model's config or fallback to our mapping
            if hasattr(self.model.config, 'id2label') and self.model.config.id2label:
                model_label = self.model.config.id2label.get(predicted_class_id, "HUMAN")
                # Convert pretrained model labels to standard format
                model_label_lower = str(model_label).lower()
                
                ai_keywords = ["fake", "spoof", "synthetic", "ai", "deepfake", "generated"]
                is_ai = any(keyword in model_label_lower for keyword in ai_keywords)
                
                if is_ai:
                    label = "AI_GENERATED"
                else:
                    label = "HUMAN"
            else:
                label = ID_TO_LABEL.get(predicted_class_id, "HUMAN")
            
            classification = Classification(label)

            inference_time_ms = (time.perf_counter() - start_time) * 1000

            logger.info(
                "Inference complete",
                classification=classification.value,
                confidence=round(confidence_score, 4),
                inference_time_ms=round(inference_time_ms, 2),
            )

            return classification, confidence_score

        except Exception as e:
            logger.error("Inference failed", error=str(e))
            raise InferenceError(
                f"Model inference failed: {e}",
                details={"error": str(e)},
            ) from e

    def predict_with_probabilities(
        self,
        input_tensors: dict[str, torch.Tensor],
    ) -> dict:
        """
        Run inference and return full probability distribution.

        Args:
            input_tensors: Preprocessed input tensors

        Returns:
            Dictionary with classification, confidence, and all probabilities
        """
        try:
            self.model.eval()

            with torch.no_grad():
                outputs = self.model(**input_tensors)

            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)

            # Get all probabilities
            probs = probabilities.squeeze().cpu().numpy()

            # Get predicted class
            confidence, predicted_class = torch.max(probabilities, dim=-1)
            predicted_class_id = predicted_class.item()
            label = ID_TO_LABEL.get(predicted_class_id, "HUMAN")

            return {
                "classification": Classification(label),
                "confidence": float(confidence.item()),
                "probabilities": {
                    "HUMAN": float(probs[0]) if len(probs) > 0 else 0.0,
                    "AI_GENERATED": float(probs[1]) if len(probs) > 1 else 0.0,
                },
            }

        except Exception as e:
            logger.error("Inference with probabilities failed", error=str(e))
            raise InferenceError(
                f"Model inference failed: {e}",
                details={"error": str(e)},
            ) from e

    def batch_predict(
        self,
        input_tensors: dict[str, torch.Tensor],
    ) -> list[tuple[Classification, float]]:
        """
        Run batch inference.

        Args:
            input_tensors: Batched preprocessed input tensors

        Returns:
            List of (Classification, confidence) tuples
        """
        try:
            self.model.eval()

            with torch.no_grad():
                outputs = self.model(**input_tensors)

            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)

            results = []
            for i in range(probabilities.shape[0]):
                confidence, predicted_class = torch.max(probabilities[i], dim=-1)
                predicted_class_id = predicted_class.item()
                label = ID_TO_LABEL.get(predicted_class_id, "HUMAN")
                results.append((Classification(label), float(confidence.item())))

            return results

        except Exception as e:
            logger.error("Batch inference failed", error=str(e))
            raise InferenceError(
                f"Batch inference failed: {e}",
                details={"error": str(e)},
            ) from e

    def get_hidden_states(
        self,
        input_tensors: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Extract hidden states for explainability.

        Args:
            input_tensors: Preprocessed input tensors

        Returns:
            Hidden state tensor from last layer
        """
        self.model.eval()

        with torch.no_grad():
            outputs = self.model(
                **input_tensors,
                output_hidden_states=True,
            )

        # Return last hidden state
        if hasattr(outputs, "hidden_states") and outputs.hidden_states:
            return outputs.hidden_states[-1]

        return torch.tensor([])
