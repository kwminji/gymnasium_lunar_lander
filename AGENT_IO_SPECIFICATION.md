# Agent Input/Output Specification

## 전체 구조

```
Environment → Perception Agent → Planning Agent → Control Agent → Environment
     ↓              (VLM)            (LLM)            (LLM)            ↑
  obs, image      state_desc      action_plan      final_action      action
```

---

## 1. Perception Agent (VLM) - 매 스텝 호출

### 📥 **입력 (Input)**

```json
{
  "observation": {
    "x_position": 0.02,
    "y_position": 1.42,
    "x_velocity": 0.05,
    "y_velocity": -0.3,
    "angle": 0.15,
    "angular_velocity": -0.02,
    "left_leg_contact": 0,
    "right_leg_contact": 0
  },
  "step": 5,
  "start": false,
  "reward": -1.2,
  "previous_action": 2
}
```

**추가 입력:**
- `image_array`: RGB 이미지 (환경 렌더링)

### 📤 **출력 (Output)**

```json
{
  "state_description": "Lander at x=0.02 near center, descending at y_vel=-0.3, angle slightly tilted right at 0.15 rad, both legs not in contact"
}
```

**저장 위치:**
```python
self.perception_history.append({
    'step': 5,
    'state_description': "Lander at x=0.02 near center..."
})
```

---

## 2. Planning Agent (LLM) - Replan 시점에만 호출

### 📥 **입력 (Input)**

#### **실험 1 (replan_interval=10) - Step 10 예시**

```json
{
  "recent_states": [
    {"step": 1, "state_description": "Lander at x=0.4 right of center..."},
    {"step": 2, "state_description": "Lander at x=0.35, descent rate increasing..."},
    {"step": 3, "state_description": "Lander at x=0.3, y_velocity=-0.8..."},
    {"step": 4, "state_description": "Lander at x=0.25, angle stable..."},
    {"step": 5, "state_description": "Lander at x=0.2, approaching center..."},
    {"step": 6, "state_description": "Lander at x=0.15, descent controlled..."},
    {"step": 7, "state_description": "Lander at x=0.1, near landing zone..."},
    {"step": 8, "state_description": "Lander at x=0.05, very close to center..."},
    {"step": 9, "state_description": "Lander at x=0.02, descent rate good..."},
    {"step": 10, "state_description": "Lander at x=0.01, almost at target..."}
  ],
  "current_step": 10,
  "observations_analyzed": 10
}
```

#### **실험 2 (replan_interval=1) - Step 5 예시**

```json
{
  "recent_states": [
    {"step": 5, "state_description": "Lander at x=0.02 near center, descending at y_vel=-0.3"}
  ],
  "current_step": 5,
  "observations_analyzed": 1
}
```

#### **실험 3 (replan_interval=3) - Step 6 예시**

```json
{
  "recent_states": [
    {"step": 4, "state_description": "Lander at x=0.25..."},
    {"step": 5, "state_description": "Lander at x=0.2..."},
    {"step": 6, "state_description": "Lander at x=0.15..."}
  ],
  "current_step": 6,
  "observations_analyzed": 3
}
```

### 📤 **출력 (Output)**

```json
{
  "trajectory_analysis": "Lander has been moving left from x=0.4 to x=0.01, successfully approaching center. Descent rate has been controlled from -0.8 to current stable rate.",
  "identified_issues": [
    {
      "issue": "Still slightly right of center at x=0.01",
      "priority_level": 3,
      "action_type": "left_engine"
    },
    {
      "issue": "Descent rate needs slight reduction y_vel=-0.3",
      "priority_level": 1,
      "action_type": "main_engine"
    }
  ],
  "planning_strategy": "Actions 1-3: Fire main engine to slow descent. Actions 4-5: Use left engine to center position. Actions 6-10: Coast while maintaining control.",
  "planned_actions": [2, 2, 2, 1, 1, 0, 0, 0, 0, 0],
  "plan_rationale": "Prioritize crash prevention first, then fine-tune position, finally conserve fuel"
}
```

**저장 위치:**
```python
self.planned_actions = [2, 2, 2, 1, 1, 0, 0, 0, 0, 0]
self.plan_index = 0
self.perception_history = []  # Clear after planning
```

---

## 3. Control Agent (LLM) - 매 스텝 호출

### 📥 **입력 (Input)**

```json
{
  "next_planned_action": 2,
  "plan_index": 3,
  "total_plan_length": 10,
  "planning_strategy": "Actions 1-3: Fire main engine to slow descent. Actions 4-5: Use left engine..."
}
```

### 📤 **출력 (Output)**

```json
{
  "reflection": "Execute plan step 3: main engine to reduce descent rate",
  "action": "2"
}
```

**실행:**
```python
final_action = 2  # Execute this action in environment
self.plan_index = 3  # Increment for next step
```

---

## 실험별 상세 시나리오

### 🔬 **실험 1: replan_interval=10**

#### **Step 0 (초기 상태)**

```
┌─────────────────────────────────────────────────────────┐
│ Perception Agent                                        │
├─────────────────────────────────────────────────────────┤
│ Input:                                                  │
│   - observation: {x=0.5, y=1.5, ...}                   │
│   - image: [RGB array]                                  │
│   - step: 0                                             │
│   - start: true                                         │
│ Output:                                                 │
│   - state_description: "Initial position x=0.5..."     │
│ → perception_history = [step_0]                        │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Planning Agent (REPLAN)                                 │
├─────────────────────────────────────────────────────────┤
│ Input:                                                  │
│   - recent_states: [step_0]                            │
│   - current_step: 0                                     │
│   - observations_analyzed: 1                            │
│ Output:                                                 │
│   - planned_actions: [1, 2, 2, 0, 3, 1, 0, 0, 2, 1]   │
│ → perception_history.clear()                           │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Control Agent                                           │
├─────────────────────────────────────────────────────────┤
│ Input:                                                  │
│   - next_planned_action: 1                             │
│   - plan_index: 1                                       │
│   - total_plan_length: 10                               │
│ Output:                                                 │
│   - action: 1                                           │
│ → Execute action 1                                      │
│ → plan_index = 1                                        │
└─────────────────────────────────────────────────────────┘
```

#### **Step 1-9 (캐시된 plan 사용)**

```
Step 1:
  Perception: obs_1 → state_1 → perception_history=[step_1]
  Planning: SKIP (use cached plan)
  Control: Execute action_1 (plan[1])
  → plan_index = 2

Step 2:
  Perception: obs_2 → state_2 → perception_history=[step_1, step_2]
  Planning: SKIP
  Control: Execute action_2 (plan[2])
  → plan_index = 3

...

Step 9:
  Perception: obs_9 → state_9 → perception_history=[step_1~9]
  Planning: SKIP
  Control: Execute action_9 (plan[9])
  → plan_index = 10
```

#### **Step 10 (두 번째 Replan)**

```
┌─────────────────────────────────────────────────────────┐
│ Perception Agent                                        │
├─────────────────────────────────────────────────────────┤
│ Input: obs_10, image_10                                │
│ Output: state_10                                        │
│ → perception_history = [step_1~10]  (10개!)           │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Planning Agent (REPLAN)                                 │
├─────────────────────────────────────────────────────────┤
│ Input:                                                  │
│   - recent_states: [step_1~10]  ← 10개 state 분석!    │
│   - current_step: 10                                    │
│   - observations_analyzed: 10                           │
│ Output:                                                 │
│   - trajectory_analysis: "Lander trajectory over..."   │
│   - planned_actions: [2, 0, 1, 2, 3, 0, 0, 1, 2, 0]   │
│ → perception_history.clear()                           │
│ → plan_index = 0                                        │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│ Control Agent                                           │
├─────────────────────────────────────────────────────────┤
│ Input: next_planned_action=2, plan_index=1             │
│ Output: action=2                                        │
│ → Execute action 2                                      │
└─────────────────────────────────────────────────────────┘
```

---

### 🔬 **실험 2: replan_interval=1**

#### **매 스텝마다 Replan**

```
Step 0:
┌────────────────────────────┐
│ Perception                 │
│ Input: obs_0, image_0      │
│ Output: state_0            │
│ perception_history=[step_0]│
└────────────────────────────┘
           ↓
┌────────────────────────────┐
│ Planning (REPLAN)          │
│ Input: [step_0]  ← 1개!    │
│ Output: plan[0~9]          │
│ perception_history=[]      │
└────────────────────────────┘
           ↓
┌────────────────────────────┐
│ Control                    │
│ Input: plan[0]             │
│ Output: action_0           │
└────────────────────────────┘

Step 1:
┌────────────────────────────┐
│ Perception                 │
│ Input: obs_1, image_1      │
│ Output: state_1            │
│ perception_history=[step_1]│
└────────────────────────────┘
           ↓
┌────────────────────────────┐
│ Planning (REPLAN)          │
│ Input: [step_1]  ← 1개!    │
│ Output: plan[0~9] (NEW)    │
│ perception_history=[]      │
└────────────────────────────┘
           ↓
┌────────────────────────────┐
│ Control                    │
│ Input: plan[0]             │
│ Output: action_0           │
└────────────────────────────┘

Step 2:
(동일 패턴 반복)
```

**특징:**
- Perception history는 항상 1개만 유지
- 매 스텝마다 새로운 10개 action 계획
- 하지만 첫 번째 action만 실행

---

### 🔬 **실험 3: replan_interval=3**

#### **Step 0 (초기 Replan)**

```
Perception: obs_0 → state_0
  perception_history = [step_0]

Planning: REPLAN
  Input: [step_0]  ← 1개
  Output: plan[0~9]
  perception_history = []

Control: Execute plan[0]
  plan_index = 1
```

#### **Step 1-2 (캐시 사용)**

```
Step 1:
  Perception: obs_1 → state_1
    perception_history = [step_1]
  Planning: SKIP
  Control: Execute plan[1]
    plan_index = 2

Step 2:
  Perception: obs_2 → state_2
    perception_history = [step_1, step_2]
  Planning: SKIP
  Control: Execute plan[2]
    plan_index = 3
```

#### **Step 3 (두 번째 Replan)**

```
Perception: obs_3 → state_3
  perception_history = [step_1, step_2, step_3]  ← 3개!

Planning: REPLAN
  Input: [step_1, step_2, step_3]  ← 3개 state 분석
  Output: NEW plan[0~9]
  perception_history = []

Control: Execute plan[0]
  plan_index = 1
```

---

## API 호출 횟수 비교 (100 스텝 기준)

### **실험 1 (interval=10)**

| Step | Perception | Planning | Control |
|------|------------|----------|---------|
| 0 | ✓ (obs_0) | ✓ (replan, 1개 입력) | ✓ |
| 1-9 | ✓ (각 1회) | ✗ | ✓ (각 1회) |
| 10 | ✓ (obs_10) | ✓ (replan, **10개 입력**) | ✓ |
| 11-19 | ✓ (각 1회) | ✗ | ✓ (각 1회) |
| 20 | ✓ (obs_20) | ✓ (replan, **10개 입력**) | ✓ |

**총계:**
- Perception: 100회
- Planning: 10회 (각각 1, 10, 10, 10... 개 입력 받음)
- Control: 100회

### **실험 2 (interval=1)**

| Step | Perception | Planning | Control |
|------|------------|----------|---------|
| 0 | ✓ | ✓ (1개 입력) | ✓ |
| 1 | ✓ | ✓ (1개 입력) | ✓ |
| 2 | ✓ | ✓ (1개 입력) | ✓ |
| ... | ... | ... | ... |

**총계:**
- Perception: 100회
- Planning: 100회 (항상 1개 입력)
- Control: 100회

### **실험 3 (interval=3)**

| Step | Perception | Planning | Control |
|------|------------|----------|---------|
| 0 | ✓ | ✓ (1개 입력) | ✓ |
| 1-2 | ✓ (각 1회) | ✗ | ✓ (각 1회) |
| 3 | ✓ | ✓ (**3개 입력**) | ✓ |
| 4-5 | ✓ (각 1회) | ✗ | ✓ (각 1회) |
| 6 | ✓ | ✓ (**3개 입력**) | ✓ |

**총계:**
- Perception: 100회
- Planning: 34회 (각각 1, 3, 3, 3... 개 입력 받음)
- Control: 100회

---

## 핵심 차이점 요약

### **Perception History 크기**

| 실험 | Step 0 | 중간 스텝 | Replan 시점 |
|------|--------|----------|-------------|
| Exp 1 (10) | 1개 | 1~9개 | **10개** |
| Exp 2 (1) | 1개 | - | **1개** (항상) |
| Exp 3 (3) | 1개 | 1~2개 | **3개** |

### **Planning Agent 입력**

- **실험 1**: 많은 history (10개) → 장기 추세 분석 가능
- **실험 2**: 최신 state만 (1개) → 즉각 반응
- **실험 3**: 중간 history (3개) → 단기 추세 분석

### **적응성 vs 비용**

| 실험 | 적응성 | Planning 비용 | 특징 |
|------|--------|--------------|------|
| Exp 1 | 낮음 | 낮음 (10회) | 장기 계획 선호 |
| Exp 2 | 높음 | 높음 (100회) | 즉각 적응 |
| Exp 3 | 중간 | 중간 (34회) | 균형잡힌 제어 |

---

## 실제 JSON 예시

### **Step 10 Planning Input (Exp 1)**

```json
{
  "recent_states": [
    {"step": 1, "state_description": "Lander at x=0.45, y=1.38, descending y_vel=-0.25"},
    {"step": 2, "state_description": "Lander at x=0.42, y=1.35, left engine fired, angle=-0.1"},
    {"step": 3, "state_description": "Lander at x=0.38, y=1.30, descent rate increasing y_vel=-0.4"},
    {"step": 4, "state_description": "Lander at x=0.34, y=1.24, main engine fired, y_vel=-0.2"},
    {"step": 5, "state_description": "Lander at x=0.30, y=1.20, moving toward center"},
    {"step": 6, "state_description": "Lander at x=0.25, y=1.15, angle corrected to 0.05"},
    {"step": 7, "state_description": "Lander at x=0.20, y=1.08, descent controlled"},
    {"step": 8, "state_description": "Lander at x=0.15, y=1.00, approaching target"},
    {"step": 9, "state_description": "Lander at x=0.10, y=0.92, nearly centered"},
    {"step": 10, "state_description": "Lander at x=0.05, y=0.85, excellent position"}
  ],
  "current_step": 10,
  "observations_analyzed": 10
}
```

이제 각 실험의 에이전트 입출력이 명확합니다! 🎯
