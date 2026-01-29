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
                 use_image_only: bool = False,
                 skip_format_instructions: bool = False):
        """
        OpenRouter VLM (Vision Language Model) for image-based control.

        Args:
            model: Model name (e.g., 'openai/gpt-5-image-mini')
            temperature: Sampling temperature
            system_prompt: System prompt
            history_len: Length of conversation history
            max_tokens: Maximum tokens to generate
            use_image_only: If True, only send image. If False, send observation + image
            skip_format_instructions: If True, use custom format from system_prompt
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
        self.skip_format_instructions = skip_format_instructions
        self.retry_count = 3  # Keep at 3 for rate limit handling
        self.retry_delay = 1.0  # Keep at 1.0 seconds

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

        text_stripped = text.strip()

        # CRITICAL: Remove any leading non-JSON characters (like dots, spaces, newlines)
        # Find the first { and start from there
        first_brace = text_stripped.find('{')
        if first_brace > 0:
            removed_prefix = text_stripped[:first_brace]
            get_logger().warn(f"Removed {len(removed_prefix)} chars before opening brace: {repr(removed_prefix[:50])}")
            text_stripped = text_stripped[first_brace:]
        elif first_brace == -1:
            get_logger().warn("No opening brace found in text")
            return None

        # CRITICAL FIX: Handle double opening braces at start (Planning Agent issue)
        # Example: {{"situation_analysis": ... → {"situation_analysis": ...
        if text_stripped.startswith('{{'):
            get_logger().warn(f"Detected double opening braces '{{{{' - fixing to single brace")
            text_stripped = '{' + text_stripped[2:]  # Remove first brace

        # Handle duplicate opening braces: {"{" → {
        if text_stripped.startswith('{"{'):
            get_logger().warn(f"Detected duplicate opening braces '{{\"{{' - fixing it")
            text_stripped = '{' + text_stripped[3:]  # Replace {"{  with {

        # Method 1: Direct parsing (standard JSON with double quotes)
        try:
            return json.loads(text_stripped)
        except:
            pass

        # Method 1.5: Parse Python dict format (single quotes)
        # VLM sometimes outputs: {'state_description': 'Lander at...'}
        try:
            import ast
            parsed_dict = ast.literal_eval(text_stripped)
            if isinstance(parsed_dict, dict):
                get_logger().info('Parsed Python dict format (single quotes) successfully')
                return parsed_dict
        except:
            pass

        # Method 2: Remove markdown code blocks
        try:
            cleaned = re.sub(r'```json\s*|\s*```', '', text_stripped)
            return json.loads(cleaned.strip())
        except:
            pass

        # Method 3: Extract first {...} block (even if incomplete)
        try:
            start = text_stripped.find('{')
            if start != -1:
                depth = 0
                end_pos = None
                for i, char in enumerate(text_stripped[start:], start):
                    if char == '{':
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0:
                            end_pos = i + 1
                            break

                if end_pos:
                    json_str = text_stripped[start:end_pos]
                    return json.loads(json_str)
                else:
                    # JSON is incomplete - try to complete it
                    get_logger().warn("JSON appears incomplete (no closing brace) - attempting to complete")
                    incomplete_json = text_stripped[start:]

                    # Count unclosed braces and brackets
                    open_braces = incomplete_json.count('{') - incomplete_json.count('}')
                    open_brackets = incomplete_json.count('[') - incomplete_json.count(']')
                    open_quotes = incomplete_json.count('"') % 2

                    # Try to close them
                    completed = incomplete_json
                    if open_quotes == 1:
                        completed += '"'
                    if open_brackets > 0:
                        completed += ']' * open_brackets
                    if open_braces > 0:
                        completed += '}' * open_braces

                    try:
                        parsed = json.loads(completed)
                        get_logger().info(f"Successfully completed incomplete JSON (added {open_braces} braces, {open_brackets} brackets)")
                        return parsed
                    except:
                        pass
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

                # Only add action format instructions if not using custom format
                if not self.skip_format_instructions:
                    system_prompt += """

CRITICAL OUTPUT REQUIREMENTS - READ CAREFULLY

YOU MUST RESPOND WITH EXACTLY THIS FORMAT:
{"reflection": "your reason here", "action": "0"}

RULES:
1. START your response with { (opening brace)
2. NO text before the JSON
3. NO markdown code blocks (no ```)
4. NO explanations after the JSON
5. Reflection: maximum 8 words
6. Action: ONLY 0, 1, 2, or 3
7. Use double quotes, not single quotes

VALID EXAMPLES (copy this format exactly):
{"reflection": "Fast descent use main", "action": "2"}
{"reflection": "Tilted left use left engine", "action": "1"}
{"reflection": "Right of center use left", "action": "1"}

INVALID - DO NOT DO THIS:
- Here's my response: {"reflection": ...}  WRONG (text before JSON)
- ```json {"reflection": ...} ```  WRONG (markdown)
- {"reflection": "...", "action": "2"} and here's why...  WRONG (text after)

YOUR FIRST CHARACTER MUST BE: {
YOUR LAST CHARACTER MUST BE: }
"""
                else:
                    # For perception agents with custom format
                    system_prompt += """

CRITICAL: Respond with ONLY valid JSON as specified in your instructions above.
NO markdown, NO explanation, NO preamble.
START YOUR RESPONSE WITH { - NOTHING ELSE!
DO NOT output double braces like {{ - output EXACTLY ONE opening brace {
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

                # Log the raw VLM output (disabled for cleaner logs)
                # get_logger().info(f'[VLM OUTPUT] {message_content}')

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
                    # For perception agents with custom format (skip_format_instructions=True)
                    if self.skip_format_instructions:
                        # Return the entire parsed JSON (e.g., {"state_description": "..."})
                        get_logger().info(f'Valid JSON parsed (custom format): {parsed_json}')
                        return parsed_json

                    # For control agents with action format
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

                    # For perception agents (custom format), do NOT try to extract action - just retry
                    if self.skip_format_instructions:
                        if attempt < self.retry_count - 1:
                            get_logger().warn(f"Perception agent JSON parse failed - retrying (attempt {attempt + 2}/{self.retry_count})")
                            time.sleep(self.retry_delay)
                            continue
                        else:
                            # Last attempt failed - will use failsafe
                            break

                    # For control agents: Try to extract action directly from text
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
                import traceback
                error_str = str(e)
                error_detail = traceback.format_exc()
                get_logger().warn(f'Attempt {attempt + 1}: Exception: {error_str}')
                get_logger().warn(f'Full traceback:\n{error_detail}')

                # Handle rate limit errors with longer delay
                if 'Rate limit exceeded' in error_str or '429' in error_str:
                    if attempt < self.retry_count - 1:
                        # Extract reset time from error if available
                        reset_match = re.search(r"'X-RateLimit-Reset':\s*'(\d+)'", error_str)
                        if reset_match:
                            reset_time_ms = int(reset_match.group(1))
                            current_time_ms = int(time.time() * 1000)
                            wait_time = max((reset_time_ms - current_time_ms) / 1000.0, 1.0)
                            wait_time = min(wait_time, 60.0)  # Cap at 60 seconds
                            get_logger().warn(f'Rate limit hit. Waiting {wait_time:.1f} seconds until reset...')
                            time.sleep(wait_time)
                        else:
                            # Default wait for rate limit
                            get_logger().warn('Rate limit hit. Waiting 5 seconds...')
                            time.sleep(5.0)
                        continue
                elif attempt < self.retry_count - 1:
                    time.sleep(self.retry_delay)
                    continue

        # Failsafe: Handle based on format type
        if self.skip_format_instructions:
            # For perception agents, return empty state description
            get_logger().warn('All attempts failed - returning failsafe state description')
            return {
                'state_description': 'Unable to describe state due to error'
            }
        else:
            # For control agents, use main engine if all attempts failed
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
