from openai import OpenAI
import json
import os
import re
import time
from gym_llm.logger import get_logger
from gym_llm.llms.base_llm import BaseLLM


class OpenAILLM(BaseLLM):
    def __init__(self, model: str, temperature: float = 0.8,
                 system_prompt: str = '', history_len: int = 10,
                 max_tokens: int = 2048,
                 reasoning_effort: str = None,
                 skip_format_instructions: bool = False):
        super().__init__(model=model, temperature=temperature,
                        system_prompt=system_prompt, history_len=history_len)
        self.history_len = history_len

        # Try OPENROUTER_API_KEY first (for unified key usage), fallback to OPENAI_API_KEY
        api_key = os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY')
        base_url = os.environ.get('OPENAI_BASE_URL', 'https://openrouter.ai/api/v1')

        self.openai_client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.skip_format_instructions = skip_format_instructions
        self.retry_count = 2  # Keep at 2 for faster response
        self.retry_delay = 0.1  # Keep at 0.1 for real-time control

    def _extract_json_from_text(self, text: str) -> dict:
        """Extract JSON from text using multiple strategies"""

        if not text or not text.strip():
            return None

        text_stripped = text.strip()

        # Method 1: Direct parsing with nested JSON unwrapping
        try:
            parsed = json.loads(text_stripped)

            # Handle list output (e.g., [1] or [2, 2, 2])
            if isinstance(parsed, list):
                if len(parsed) > 0 and isinstance(parsed[0], (int, str)):
                    try:
                        action_value = int(parsed[0])
                        if action_value in [0, 1, 2, 3]:
                            get_logger().info(f'Parsed list format, extracted action: {action_value}')
                            return {'reflection': 'From list format', 'action': action_value}
                    except (ValueError, TypeError):
                        pass
                # If it's a list but not valid, return None and try other methods
                get_logger().warn(f'Parsed list but could not extract valid action: {parsed}')
                return None

            # Check for wrapper object with nested JSON string
            # e.g., {"commentary": "{\"reflection\": ..., \"action\": ...}"}
            if isinstance(parsed, dict) and len(parsed) == 1:
                key = list(parsed.keys())[0]
                value = parsed[key]

                # If value is a JSON string, try to parse it
                if isinstance(value, str) and value.strip().startswith('{'):
                    try:
                        inner_json = json.loads(value)
                        # Use inner JSON if it has the fields we need
                        if isinstance(inner_json, dict) and ('action' in inner_json or 'reflection' in inner_json or 'state_description' in inner_json):
                            get_logger().info(f'Unwrapped nested JSON from wrapper key: "{key}"')
                            return inner_json
                    except:
                        pass

            return parsed
        except:
            pass

        # Method 1.5: Parse Python dict format (single quotes)
        # LLM sometimes outputs: {'reflection': 'Coast', 'action': '0'}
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

        # Method 2.5: Fix common LLM JSON formatting errors
        # Try in order: direct parse -> remove leading text -> fix {"{ pattern

        # STEP 1: Try direct parse first (most common case)
        try:
            result = json.loads(text_stripped)
            get_logger().info('Direct JSON parse successful')
            return result
        except:
            pass

        # STEP 2: Remove leading text if exists
        first_brace = text_stripped.find('{')
        if first_brace > 0:
            get_logger().info(f'Removing leading text before brace (position {first_brace})')
            text_stripped = text_stripped[first_brace:]

            # Try parsing after removing leading text
            try:
                result = json.loads(text_stripped.strip())
                get_logger().info('Successfully parsed after removing leading text')
                return result
            except:
                pass

        # STEP 3: Fix {"{ pattern if exists
        # LLM outputs: {"{"situation_analysis" instead of {"situation_analysis"
        if '{"{"' in text_stripped:
            get_logger().info('Fixing double-brace pattern: {"{" -> {"')
            # Use simple string replace for clarity
            fixed = text_stripped.replace('{"{"', '{"')

            # Try parsing after fixing pattern
            try:
                result = json.loads(fixed.strip())
                get_logger().info('Successfully parsed after fixing double-brace pattern')
                return result
            except Exception as e:
                error_msg = str(e)[:100]
                get_logger().debug(f'After fixing double-brace pattern, still failed: {error_msg}')
                pass

        # Method 3: Extract first {...} block
        try:
            start = text_stripped.find('{')
            if start != -1:
                depth = 0
                for i, char in enumerate(text_stripped[start:], start):
                    if char == '{':
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0:
                            json_str = text_stripped[start:i+1]
                            # Also try to fix formatting errors in extracted JSON
                            json_str_fixed = re.sub(r'\{"\{', r'{"', json_str)
                            try:
                                return json.loads(json_str_fixed)
                            except:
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

    def _extract_action_from_reasoning(self, reasoning_text: str) -> dict:
        """Extract action from reasoning field (for models with CoT)"""
        if not reasoning_text:
            return None
        
        get_logger().info('='*50)
        get_logger().info('REASONING FIELD DETECTED:')
        get_logger().info(reasoning_text)  
        get_logger().info('='*50)
        
        patterns = [
            # JSON formats
            (r'\{[^{}]*["\']?reflection["\']?\s*:\s*["\']([^"\']*)["\'][^{}]*["\']?action["\']?\s*:\s*["\']?(\d+)["\']?[^{}]*\}', 'json1'),
            (r'\{[^{}]*["\']?action["\']?\s*:\s*["\']?(\d+)["\']?[^{}]*["\']?reflection["\']?\s*:\s*["\']([^"\']*)["\'][^{}]*\}', 'json2'),
            
            # Explicit action mentions
            (r'(?:action|Action|ACTION)[\s:=]+(\d+)', 'action_num'),
            (r'(?:use|fire|choose|select)[\s]+action[\s]+(\d+)', 'use_action'),
            
            # Engine mentions
            (r'(?:fire|use)[\s]+(?:the[\s]+)?(?:main|MAIN)[\s]+(?:engine|thruster)', 'main_engine'),
            (r'(?:fire|use)[\s]+(?:the[\s]+)?(?:left|LEFT)[\s]+(?:engine|thruster)', 'left_engine'),
            (r'(?:fire|use)[\s]+(?:the[\s]+)?(?:right|RIGHT)[\s]+(?:engine|thruster)', 'right_engine'),
            (r'(?:do|doing)[\s]+nothing', 'do_nothing'),
            
            # Decision statements
            (r'(?:Therefore|So|Thus|Hence),?\s+(?:I|we)?\s*(?:should|must|will|need to)?\s*(?:use|fire|choose|select)\s+(?:action\s+)?(\d+)', 'decision'),
            (r'(?:The|My)\s+(?:best|chosen|selected)\s+action\s+is\s+(\d+)', 'best_action'),
        ]
        
        for pattern, pattern_type in patterns:
            matches = re.finditer(pattern, reasoning_text, re.IGNORECASE | re.DOTALL)
            for match in matches:
                try:
                    if pattern_type == 'json1':
                        reflection = match.group(1)
                        action = int(match.group(2))
                        if action in [0, 1, 2, 3]:
                            get_logger().info(f'Extracted from reasoning: {pattern_type} -> action={action}')
                            return {'reflection': reflection, 'action': action}
                    elif pattern_type == 'json2':
                        action = int(match.group(1))
                        reflection = match.group(2)
                        if action in [0, 1, 2, 3]:
                            get_logger().info(f'Extracted from reasoning: {pattern_type} -> action={action}')
                            return {'reflection': reflection, 'action': action}
                    elif pattern_type in ['action_num', 'use_action', 'decision', 'best_action']:
                        action = int(match.group(1))
                        if action in [0, 1, 2, 3]:
                            get_logger().info(f'Extracted from reasoning: {pattern_type} -> action={action}')
                            return {'reflection': 'From reasoning', 'action': action}
                    elif pattern_type == 'main_engine':
                        get_logger().info(f'Extracted from reasoning: {pattern_type} -> action=2')
                        return {'reflection': 'Main engine', 'action': 2}
                    elif pattern_type == 'left_engine':
                        get_logger().info(f'Extracted from reasoning: {pattern_type} -> action=1')
                        return {'reflection': 'Left engine', 'action': 1}
                    elif pattern_type == 'right_engine':
                        get_logger().info(f'Extracted from reasoning: {pattern_type} -> action=3')
                        return {'reflection': 'Right engine', 'action': 3}
                    elif pattern_type == 'do_nothing':
                        get_logger().info(f'Extracted from reasoning: {pattern_type} -> action=0')
                        return {'reflection': 'Do nothing', 'action': 0}
                except (ValueError, IndexError):
                    continue
        
        # Last resort: Look for action type mentions (more reliable than random numbers)
        # Check for action type keywords first
        if 'coast' in reasoning_text.lower() or 'do nothing' in reasoning_text.lower():
            get_logger().info('Extracted from reasoning keywords: coast -> action=0')
            return {'reflection': 'Coast from reasoning', 'action': 0}

        if 'main engine' in reasoning_text.lower() or 'main thruster' in reasoning_text.lower():
            get_logger().info('Extracted from reasoning keywords: main engine -> action=2')
            return {'reflection': 'Main engine from reasoning', 'action': 2}

        if 'left engine' in reasoning_text.lower() or 'left thruster' in reasoning_text.lower():
            get_logger().info('Extracted from reasoning keywords: left engine -> action=1')
            return {'reflection': 'Left engine from reasoning', 'action': 1}

        if 'right engine' in reasoning_text.lower() or 'right thruster' in reasoning_text.lower():
            get_logger().info('Extracted from reasoning keywords: right engine -> action=3')
            return {'reflection': 'Right engine from reasoning', 'action': 3}

        # Very last resort: Find last valid number (0-3) - but warn about it
        all_numbers = re.findall(r'\b([0-3])\b', reasoning_text)
        if all_numbers:
            last_valid = all_numbers[-1]
            get_logger().warn(f'⚠️ Using last number from reasoning (unreliable): {last_valid}')
            return {'reflection': 'Last number (unreliable)', 'action': int(last_valid)}
        
        get_logger().warn('No action pattern matched in reasoning')
        return None
        
    def generate(self):
        action = None
        reflection = ''

        for attempt in range(self.retry_count):
            try:
                system_prompt = self.system_prompt

                # Set max_tokens based on reasoning_effort
                if self.reasoning_effort == "high":
                    max_tokens_to_use = 4000
                elif self.reasoning_effort == "medium":
                    max_tokens_to_use = 3000
                elif self.reasoning_effort == "low":
                    max_tokens_to_use = 2500
                else:
                    # Use config value instead of hardcoded 1000
                    max_tokens_to_use = self.max_tokens

                # Removed unnecessary log output for max_tokens

                # Only add format instructions for control agents (not planning/perception agents)
                if not self.skip_format_instructions:
                    system_prompt += """

CRITICAL OUTPUT REQUIREMENTS:
1. Output ONLY a single JSON object with exactly 2 fields
2. Format EXACTLY: {{"reflection": "brief reason", "action": "0"}}
3. NO wrapper objects, NO meta-commentary, NO nested JSON strings
4. Reflection must be under 8 words
5. Action must be 0, 1, 2, or 3 (as a string)

CORRECT - Copy this format exactly:
{{"reflection": "Fast descent use main", "action": "2"}}
{{"reflection": "Coast to maintain stability", "action": "0"}}

WRONG - DO NOT output these:
{{"commentary": "..."}}  ❌ Wrong field name!
{{"result": {{"reflection": ...}}}}  ❌ NO nesting!
{{"commentary to=assistant final": "..."}}  ❌ NO wrapper!
{{{{\"reflection\": ...}}}}  ❌ NO double braces!

Your response must be EXACTLY this structure:
{{
  "reflection": "your reason in max 8 words",
  "action": "0"
}}

NO other keys, NO other text, NO wrapper objects!
"""
                else:
                    # For planning/perception agents, just enforce JSON
                    system_prompt += """

CRITICAL: Respond with ONLY valid JSON as specified in your instructions above.
NO markdown, NO explanation, NO preamble.
START YOUR RESPONSE WITH {{ - NOTHING ELSE!
DO NOT output {{ twice - output EXACTLY ONE opening brace.
"""
                
                # Use proper history_len setting
                history_to_send = list(self.history)[-self.history_len:] if len(self.history) > self.history_len else list(self.history)
                
                api_params = {
                    'model': self.model,
                    'messages': [{'role': 'system', 'content': system_prompt}] + history_to_send,
                    'temperature': self.temperature,
                    'max_tokens': max_tokens_to_use,
                    'response_format': {"type": "json_object"}
                }
                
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

                # Log the raw LLM output (disabled for cleaner logs)
                # get_logger().info(f'[LLM OUTPUT] {message_content}')

                # Handle token limit or empty content
                if choice.finish_reason == 'length' or not message_content or not message_content.strip():
                    get_logger().warn(f'Attempt {attempt + 1}: Token limit or empty content')

                    # For planning/perception agents: Do NOT use reasoning field
                    if self.skip_format_instructions:
                        get_logger().warn('⚠️ Custom format agent (planning/perception) needs complete JSON in content field')
                        get_logger().warn('Reasoning field cannot be used - need structured JSON with all required fields')
                        if attempt < self.retry_count - 1:
                            time.sleep(self.retry_delay)
                            continue
                        break  # Will use failsafe

                    # For control agents: Try extracting from reasoning field
                    if hasattr(choice.message, 'reasoning') and choice.message.reasoning:
                        reasoning_text = choice.message.reasoning
                        get_logger().info(f'Attempting extraction from reasoning (len={len(reasoning_text)})')

                        parsed_from_reasoning = self._extract_action_from_reasoning(reasoning_text)
                        if parsed_from_reasoning:
                            action = parsed_from_reasoning.get('action')
                            reflection = parsed_from_reasoning.get('reflection', '')

                            if action in [0, 1, 2, 3]:
                                get_logger().info(f'Successfully extracted: action={action}')
                                break

                    if attempt < self.retry_count - 1:
                        time.sleep(self.retry_delay)
                        continue
                    break
                
                # Parse JSON - try multiple strategies
                parsed_json = self._extract_json_from_text(message_content)

                if parsed_json:
                    # For planning/perception agents, return the entire parsed JSON
                    if self.skip_format_instructions:
                        get_logger().info(f'Valid JSON parsed (custom format): {parsed_json}')
                        # Store the entire JSON and break
                        action = parsed_json  # We'll return this as-is
                        reflection = ''
                        break

                    # For control agents, validate action field
                    action = parsed_json.get('action', None)
                    reflection = parsed_json.get('reflection', '')

                    # Convert action to int - handle multiple formats
                    if isinstance(action, str):
                        # Remove quotes and whitespace
                        action = action.strip().strip('"').strip("'")
                        try:
                            action = int(action)
                        except:
                            # Try to extract number from string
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
                        get_logger().warn(f'Invalid action: {action}, trying reasoning field...')
                        # Try to extract from reasoning field as fallback
                        if hasattr(choice.message, 'reasoning') and choice.message.reasoning:
                            parsed_from_reasoning = self._extract_action_from_reasoning(choice.message.reasoning)
                            if parsed_from_reasoning and parsed_from_reasoning.get('action') in [0, 1, 2, 3]:
                                action = parsed_from_reasoning.get('action')
                                reflection = parsed_from_reasoning.get('reflection', reflection)
                                get_logger().info(f'Extracted from reasoning: action={action}')
                                break

                        if attempt < self.retry_count - 1:
                            time.sleep(self.retry_delay)
                            continue
                else:
                    get_logger().warn(f'Failed to parse JSON from: {message_content[:100]}')
                    # Try to extract action directly from text
                    # Look for action patterns in text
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
                error_detail = traceback.format_exc()
                get_logger().warn(f'Attempt {attempt + 1}: Exception: {str(e)}')
                get_logger().warn(f'Full traceback:\n{error_detail}')
                if attempt < self.retry_count - 1:
                    time.sleep(self.retry_delay)
                    continue

        # For planning/perception agents, return the parsed JSON as-is
        if self.skip_format_instructions:
            if isinstance(action, dict):
                return action
            else:
                get_logger().warn('Failed to parse valid JSON for custom format agent')
                return {}

        # For control agents, validate and return action
        if action is None or action not in [0, 1, 2, 3]:
            get_logger().warn('All attempts failed - using failsafe action 2 (main engine)')
            action = 2
            reflection = 'Failsafe main engine'

        return {
            'reflection': reflection,
            'action': action
        }