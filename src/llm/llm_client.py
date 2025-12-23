"""
LLM Client for interacting with Ollama API.
"""

import logging
from typing import Optional, Dict
import requests
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMClient:
    """
    Client for interacting with Ollama LLM API.
    """
    
    def __init__(
        self,
        model: str = "llama3:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_tokens: int = 512
    ):
        """
        Initialize LLM client.
        
        Args:
            model: Ollama model name
            base_url: Ollama API base URL
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        """
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        logger.info(f"Initialized LLMClient with model: {model}")
    
    def _warm_up_model(self):
        """
        Warm up the model by making a small test request.
        This ensures the model is loaded in memory.
        """
        try:
            url = f"{self.base_url}/api/generate"
            payload = {
                "model": self.model,
                "prompt": "test",
                "stream": False,
                "options": {
                    "num_predict": 1
                }
            }
            response = requests.post(url, json=payload, timeout=30)
            # Don't raise on error here, just try to warm up
            if response.status_code == 200:
                logger.info("Model warmed up successfully")
        except Exception as e:
            logger.debug(f"Model warm-up failed (this is okay): {e}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: int = 2
    ) -> str:
        """
        Generate text using LLM.
        
        Args:
            prompt: Input prompt
            system_prompt: Optional system prompt
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            retries: Number of retry attempts
            
        Returns:
            Generated text
        """
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature if temperature is not None else self.temperature,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        # Try with retries
        last_error = None
        for attempt in range(retries + 1):
            try:
                response = requests.post(url, json=payload, timeout=180)
                
                if response.status_code == 200:
                    result = response.json()
                    response_text = result.get('response', '').strip()
                    if response_text:
                        return response_text
                    else:
                        logger.warning("Empty response from LLM")
                        return "I apologize, but I received an empty response. Please try again."
                
                elif response.status_code == 500:
                    # Model might not be loaded, try to warm it up
                    if attempt < retries:
                        logger.warning(f"500 error on attempt {attempt + 1}, warming up model...")
                        self._warm_up_model()
                        time.sleep(2)  # Wait a bit for model to load
                        continue
                    else:
                        error_msg = response.text
                        logger.error(f"LLM API returned 500 after {retries + 1} attempts: {error_msg}")
                        raise requests.exceptions.HTTPError(
                            f"500 Server Error: {error_msg}",
                            response=response
                        )
                else:
                    response.raise_for_status()
                    
            except requests.exceptions.Timeout:
                if attempt < retries:
                    logger.warning(f"Timeout on attempt {attempt + 1}, retrying...")
                    time.sleep(2)
                    continue
                else:
                    raise
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < retries:
                    logger.warning(f"Request failed on attempt {attempt + 1}, retrying...")
                    time.sleep(1)
                    continue
                else:
                    logger.error(f"LLM API call failed after {retries + 1} attempts: {e}")
                    raise
        
        # Should not reach here, but just in case
        if last_error:
            raise last_error
        raise Exception("Failed to generate response")
    
    def is_available(self) -> bool:
        """
        Check if Ollama is available and model is loaded.
        
        Returns:
            True if available, False otherwise
        """
        try:
            url = f"{self.base_url}/api/tags"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            
            # Check if model is available
            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]
            
            if self.model in model_names:
                logger.info(f"Model {self.model} is available")
                # Try to warm up the model
                try:
                    self._warm_up_model()
                except:
                    pass  # Warm-up is optional
                return True
            else:
                logger.warning(f"Model {self.model} not found. Available models: {model_names}")
                return False
        except Exception as e:
            logger.warning(f"Ollama not available: {e}")
            return False

