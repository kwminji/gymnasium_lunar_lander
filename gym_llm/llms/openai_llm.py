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
                 reasoning_effort: str = None):
        super().__init__(model=model, temperature=temperature, 
                        system_prompt=system_prompt, history_len=history_len)
        self.history_len = history_len

        api_key = os.environ.get('OPENAI_API_KEY')
        base_url = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
        
        self.openai_client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.retry_count = 2  # Reduced from 3 for faster response
        self.retry_delay = 0.1  # Reduced from 0.5 for real-time control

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
        
        # Last resort: Find last valid number (0-3)
        all_numbers = re.findall(r'\b([0-3])\b', reasoning_text)
        if all_numbers:
            last_valid = all_numbers[-1]
            get_logger().info(f'Using last valid number from reasoning: {last_valid}')
            return {'reflection': 'Last number', 'action': int(last_valid)}
        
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
                    max_tokens_to_use = 1000
                
                system_prompt += """

CRITICAL OUTPUT REQUIREMENTS:
1. Respond with ONLY valid JSON
2. Format: {{"reflection": "brief reason", "action": "0"}}
3. Reflection must be under 8 words
4. Action must be 0, 1, 2, or 3
5. NO markdown, NO explanation, NO preamble

Valid examples:
{{"reflection": "Fast descent use main", "action": "2"}}
{{"reflection": "Tilted left use left engine", "action": "1"}}

START YOUR RESPONSE WITH {{ - NOTHING ELSE!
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
                    
                    # Try extracting from reasoning field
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