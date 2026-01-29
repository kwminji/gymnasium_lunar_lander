from openai import OpenAI
import json
import os
import re
import time
import base64
from gym_llm.logger import get_logger
from gym_llm.llms.base_llm import BaseLLM


class OpenRouterVLM(BaseLLM):
    def __init__(self, model: str, temperature: float = 0.8,
                 system_prompt: str = '', history_len: int = 10,
                 max_tokens: int = 2048,
                 use_image_only: bool = False):
        """
        OpenRouter VLM (Vision Language Model) for image-based control.

        Args:
            model: Model name (e.g., 'openai/gpt-5-image-mini')
            temperature: Sampling temperature
            system_prompt: System prompt
            history_len: Length of conversation history
            max_tokens: Maximum tokens to generate
            use_image_only: If True, only send image. If False, send observation + image
        """
        super().__init__(model=model, temperature=temperature,
                        system_prompt=system_prompt, history_len=history_len)
        self.history_len = history_len

        api_key = os.environ.get('OPENROUTER_API_KEY')
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        self.openai_client = OpenAI(
            api_key=api_key,
            base_url='https://openrouter.ai/api/v1'
        )
        self.max_tokens = max_tokens
        self.use_image_only = use_image_only
        self.retry_count = 2
        self.retry_delay = 0.1

    def _encode_image_to_base64(self, image_array) -> str:
        """
        Encode numpy array image to base64 data URL.

        Args:
            image_array: RGB numpy array (H, W, 3)

        Returns:
            Base64 data URL string
        """
        import cv2

        # Convert RGB to BGR for cv2
        image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

        # Encode to JPEG
        _, buffer = cv2.imencode('.jpg', image_bgr)

        # Convert to base64
        base64_image = base64.b64encode(buffer).decode('utf-8')

        return f"data:image/jpeg;base64,{base64_image}"

    def _extract_json_from_text(self, text: str) -> dict:
        """Extract JSON from text using multiple strategies"""

        if not text or not text.strip():
            return None

        # Method 1: Direct parsing
        try:
            return json.loads(text.strip())
        except:
            pass

        # Method 2: Remove markdown code blocks
        try:
            cleaned = re.sub(r'```json\s*|\s*```', '', text)
            return json.loads(cleaned.strip())
        except:
            pass

        # Method 3: Extract first {...} block
        try:
            start = text.find('{')
            if start != -1:
                depth = 0
                for i, char in enumerate(text[start:], start):
                    if char == '{':
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0:
                            json_str = text[start:i+1]
                            return json.loads(json_str)
        except:
            pass

        # Method 4: Regex extraction for key-value pairs
        try:
            reflection_match = re.search(r'["\']reflection["\']\s*:\s*["\']([^"\']*)["\']', text)
            action_match = re.search(r'["\']action["\']\s*:\s*["\']?(\d+)["\']?', text)

            if action_match:
                return {
                    'reflection': reflection_match.group(1) if reflection_match else '',
                    'action': int(action_match.group(1))
                }
        except:
            pass

        return None

    def generate(self, image_array=None):
        """
        Generate action from observation and/or image.

        Args:
            image_array: RGB numpy array (H, W, 3) from env.render()

        Returns:
            dict with 'reflection' and 'action'
        """
        action = None
        reflection = ''

        for attempt in range(self.retry_count):
            try:
                system_prompt = self.system_prompt

                system_prompt += """

CRITICAL OUTPUT REQUIREMENTS:
1. Respond with ONLY valid JSON
2. Format: {"reflection": "brief reason", "action": "0"}
3. Reflection must be under 8 words
4. Action must be 0, 1, 2, or 3
5. NO markdown, NO explanation, NO preamble

Valid examples:
{"reflection": "Fast descent use main", "action": "2"}
{"reflection": "Tilted left use left engine", "action": "1"}

START YOUR RESPONSE WITH { - NOTHING ELSE!
"""

                # Use proper history_len setting
                history_to_send = list(self.history)[-self.history_len:] if len(self.history) > self.history_len else list(self.history)

                # Build messages with image if provided
                messages = [{'role': 'system', 'content': system_prompt}]

                # Add history, converting image content if needed
                for msg in history_to_send:
                    messages.append(msg)

                api_params = {
                    'model': self.model,
                    'messages': messages,
                    'max_tokens': self.max_tokens,
                }

                # Only add temperature if it's not 0 (some models don't support it)
                if self.temperature is not None and self.temperature > 0:
                    api_params['temperature'] = self.temperature

                response = self.openai_client.chat.completions.create(**api_params)

                # Log token usage
                if hasattr(response, 'usage') and response.usage:
                    get_logger().info(f'Token usage - Prompt: {response.usage.prompt_tokens}, '
                                     f'Completion: {response.usage.completion_tokens}, '
                                     f'Total: {response.usage.total_tokens}')

                if not response.choices or len(response.choices) == 0:
                    if attempt < self.retry_count - 1:
                        get_logger().warn(f'Attempt {attempt + 1}: Empty response, retrying')
                        time.sleep(self.retry_delay)
                        continue
                    break

                choice = response.choices[0]
                message_content = choice.message.content

                # Handle token limit or empty content
                if choice.finish_reason == 'length' or not message_content or not message_content.strip():
                    get_logger().warn(f'Attempt {attempt + 1}: Token limit or empty content')

                    if attempt < self.retry_count - 1:
                        time.sleep(self.retry_delay)
                        continue
                    break

                # Parse JSON - try multiple strategies
                parsed_json = self._extract_json_from_text(message_content)

                if parsed_json:
                    action = parsed_json.get('action', None)
                    reflection = parsed_json.get('reflection', '')

                    # Convert action to int - handle multiple formats
                    if isinstance(action, str):
                        action = action.strip().strip('"').strip("'")
                        try:
                            action = int(action)
                        except:
                            num_match = re.search(r'(\d)', action)
                            if num_match:
                                action = int(num_match.group(1))
                            else:
                                action = None

                    # Validate action
                    if action is not None and action in [0, 1, 2, 3]:
                        get_logger().info(f'Valid action parsed: {action}, reflection: {reflection[:50]}')
                        break
                    else:
                        get_logger().warn(f'Invalid action: {action}')

                        if attempt < self.retry_count - 1:
                            time.sleep(self.retry_delay)
                            continue
                else:
                    get_logger().warn(f'Failed to parse JSON from: {message_content[:100]}')

                    # Try to extract action directly from text
                    action_patterns = [
                        r'"action"\s*:\s*"?(\d)"?',
                        r'action["\']?\s*[:=]\s*["\']?(\d)',
                        r'\baction\s+(\d)\b',
                        r'action\s*=\s*(\d)',
                    ]
                    for pattern in action_patterns:
                        match = re.search(pattern, message_content, re.IGNORECASE)
                        if match:
                            try:
                                extracted_action = int(match.group(1))
                                if extracted_action in [0, 1, 2, 3]:
                                    action = extracted_action
                                    reflection = 'Extracted from text'
                                    get_logger().info(f'Extracted action from text pattern: {action}')
                                    break
                            except:
                                continue

                    if action in [0, 1, 2, 3]:
                        break

                    if attempt < self.retry_count - 1:
                        time.sleep(self.retry_delay)
                        continue

            except Exception as e:
                get_logger().warn(f'Attempt {attempt + 1}: Exception: {str(e)}')
                if attempt < self.retry_count - 1:
                    time.sleep(self.retry_delay)
                    continue

        # Failsafe: Use main engine if all attempts failed
        if action is None or action not in [0, 1, 2, 3]:
            get_logger().warn('All attempts failed - using failsafe action 2 (main engine)')
            action = 2
            reflection = 'Failsafe main engine'

        return {
            'reflection': reflection,
            'action': action
        }

    def add_user_message_with_image(self, text_content: str, image_array):
        """
        Add a user message with both text and image to history.

        Args:
            text_content: Text observation data (JSON string)
            image_array: RGB numpy array (H, W, 3)
        """
        if image_array is None:
            # No image, just add text
            self.history.append({
                'role': 'user',
                'content': text_content
            })
            return

        # Encode image to base64
        base64_image = self._encode_image_to_base64(image_array)

        if self.use_image_only:
            # Image-only mode: only send image with minimal prompt
            content = [
                {
                    'type': 'text',
                    'text': 'What action should I take? Respond with JSON format: {"reflection": "reason", "action": "0-3"}'
                },
                {
                    'type': 'image_url',
                    'image_url': {
                        'url': base64_image
                    }
                }
            ]
        else:
            # Observation + image mode: send both
            content = [
                {
                    'type': 'text',
                    'text': text_content
                },
                {
                    'type': 'image_url',
                    'image_url': {
                        'url': base64_image
                    }
                }
            ]

        self.history.append({
            'role': 'user',
            'content': content
        })
