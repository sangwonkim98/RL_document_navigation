"""
Hierarchical QA with RL-guided Document Navigation

Example: 2-hop question에서 RL이 읽을 문서 순서를 추천하고,
LLM이 각 단계마다 다음에 뭘 찾아야 하는지 판단하면서 답변 구성
"""

import numpy as np
from typing import List, Dict, Tuple


# ============================================================================
# MOCK DATA: HotpotQA 2-hop 예제
# ============================================================================

EXAMPLE_DATA = {
    "question": "What is the nationality of the designer of the Eiffel Tower?",

    "intermediate_steps": [
        {
            "step": 1,
            "sub_question": "Who designed the Eiffel Tower?",
            "expected_document": "Eiffel Tower"
        },
        {
            "step": 2,
            "sub_question": "What is Gustave Eiffel's nationality?",
            "expected_document": "Gustave Eiffel"
        }
    ],

    "retrieved_documents": [
        {
            "id": 0,
            "title": "Eiffel Tower",
            "content": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
                       "It was designed by Gustave Eiffel and completed in 1889.",
            "is_support": True,  # Step 1 답변용
            "hop": 1
        },
        {
            "id": 1,
            "title": "Paris Landmarks",
            "content": "Paris has many famous landmarks including the Eiffel Tower, "
                       "Notre-Dame, and the Louvre Museum.",
            "is_support": False,  # Distractor (직접 답 X)
            "hop": 0
        },
        {
            "id": 2,
            "title": "Gustave Eiffel",
            "content": "Gustave Eiffel (1832-1923) was a French engineer and architect. "
                       "He is best known for designing the Eiffel Tower.",
            "is_support": True,  # Step 2 답변용
            "hop": 2
        },
        {
            "id": 3,
            "title": "Iron Structures",
            "content": "Wrought iron has been used in construction for centuries...",
            "is_support": False,  # Distractor
            "hop": 0
        },
        {
            "id": 4,
            "title": "French Engineers",
            "content": "France has produced many renowned engineers...",
            "is_support": False,  # Distractor
            "hop": 0
        }
    ]
}


# ============================================================================
# MOCK RL MODEL: Policy Network (확률 분포 생성)
# ============================================================================

class MockRLPolicy:
    """
    실제로는 trained PPO model의 policy network이지만,
    여기선 mock으로 구현 (visited_mask와 현재 상태 고려)
    """

    def __init__(self):
        # 학습된 모델이 각 문서에 부여할 relevance scores (mock data)
        self.base_relevance = {
            0: 0.85,  # Eiffel Tower - 높음
            1: 0.40,  # Paris Landmarks - 낮음
            2: 0.88,  # Gustave Eiffel - 높음
            3: 0.15,  # Iron Structures - 매우 낮음
            4: 0.20,  # French Engineers - 낮음
        }

    def get_action_probabilities(self,
                                  question: str,
                                  docs: List[Dict],
                                  visited_mask: np.ndarray,
                                  current_context: str,
                                  steps: int) -> np.ndarray:
        """
        현재 상태에서 각 문서를 선택할 조건부 확률

        Args:
            question: 원래 질문
            docs: 모든 검색된 문서들
            visited_mask: 이미 읽은 문서 표시 [1,0,1,0,...]
            current_context: 지금까지 읽은 컨텍스트 (시각화용)
            steps: 현재 스텝 수

        Returns:
            action_probs: shape (num_docs + 1,)
                        [prob_doc0, prob_doc1, ..., prob_STOP]
        """
        probs = np.zeros(len(docs) + 1)

        # 1. Base relevance (RL이 학습한 절대값)
        for i, doc in enumerate(docs):
            probs[i] = self.base_relevance[doc["id"]]

        # 2. 이미 읽은 문서 패널티
        probs[:len(docs)] *= (1 - visited_mask)  # 읽은 곳은 0으로

        # 3. 정규화
        total_prob = np.sum(probs[:len(docs)])
        if total_prob > 0:
            probs[:len(docs)] /= total_prob

        # 4. STOP 확률 (컨텍스트가 충분하면 높아짐)
        # Mock: 2단계에서만 높음
        if steps >= 2:
            stop_prob = 0.6
        else:
            stop_prob = 0.05

        probs[len(docs)] = stop_prob

        # 정규화
        probs /= np.sum(probs)

        return probs


# ============================================================================
# LLM MOCK: 각 단계에서 추론
# ============================================================================

class MockLLM:
    """실제로는 Claude/GPT를 부르지만, mock으로 구현"""

    def __init__(self):
        self.call_count = 0

    def call(self,
             question: str,
             current_context: str,
             step: int) -> Dict:
        """
        LLM을 호출해서 현재까지의 컨텍스트로 추론
        """
        self.call_count += 1

        print(f"\n{'='*70}")
        print(f"[LLM CALL {self.call_count}]")
        print(f"{'='*70}")
        print(f"Question: {question}")
        print(f"\nContext (Step {step}):\n{current_context[:200]}...")

        # Mock responses based on step
        if step == 1:
            response = {
                "finding": "Gustave Eiffel",
                "reasoning": "The Eiffel Tower document mentions that it was designed by Gustave Eiffel.",
                "next_question": "What is Gustave Eiffel's nationality?",
                "confidence": 0.9
            }
        elif step == 2:
            response = {
                "finding": "French",
                "reasoning": "Gustave Eiffel was a French engineer (1832-1923).",
                "next_question": None,  # Final answer
                "confidence": 0.95
            }
        else:
            response = {
                "finding": "Unknown",
                "reasoning": "Insufficient information",
                "next_question": None,
                "confidence": 0.3
            }

        print(f"Response: {response['finding']}")
        print(f"Reasoning: {response['reasoning']}")

        return response


# ============================================================================
# MAIN LOOP: Hierarchical QA with RL Guidance
# ============================================================================

class HierarchicalQAAgent:

    def __init__(self, rl_policy: MockRLPolicy, llm: MockLLM):
        self.rl_policy = rl_policy
        self.llm = llm

    def run(self, question: str, docs: List[Dict], max_steps: int = 5):
        """
        Hierarchical QA 실행

        Flow:
        1. RL이 "다음 뭘 읽을까?" 확률 계산
        2. LLM이 현재 컨텍스트로 추론 (LLM 콜)
        3. visited_mask 업데이트
        4. 반복
        """

        print(f"\n{'#'*70}")
        print(f"# Hierarchical QA Task")
        print(f"# Question: {question}")
        print(f"{'#'*70}")

        # 상태 초기화
        visited_mask = np.zeros(len(docs))
        current_context = ""
        steps = 0
        answers = []

        for step in range(1, max_steps + 1):
            steps = step

            print(f"\n[Step {step}]")
            print(f"Visited: {[i for i, v in enumerate(visited_mask) if v == 1]}")

            # ============================================================
            # 1. RL이 다음 문서 추천 (조건부 확률)
            # ============================================================
            action_probs = self.rl_policy.get_action_probabilities(
                question=question,
                docs=docs,
                visited_mask=visited_mask,
                current_context=current_context,
                steps=steps
            )

            print(f"\nRL Action Probabilities:")
            for i, prob in enumerate(action_probs[:-1]):
                doc = docs[i]
                marker = " ← SUPPORT" if doc["is_support"] else ""
                print(f"  Doc {i} ({doc['title'][:20]}): {prob:.3f}{marker}")
            print(f"  STOP: {action_probs[-1]:.3f}")

            # ============================================================
            # 2. STOP 여부 판단
            # ============================================================
            if action_probs[-1] > 0.5:  # STOP 확률이 높으면
                print(f"\n→ RL recommends STOP (prob={action_probs[-1]:.3f})")
                break

            # ============================================================
            # 3. 다음 읽을 문서 선택 (RL 확률 기반)
            # ============================================================
            # Greedy: 최고 확률 선택 (또는 sampling 가능)
            next_doc_idx = np.argmax(action_probs[:-1])
            next_doc = docs[next_doc_idx]

            print(f"\n→ RL recommends: Doc {next_doc_idx} ({next_doc['title']})")
            print(f"   (Probability: {action_probs[next_doc_idx]:.3f})")

            if visited_mask[next_doc_idx] == 1:
                print(f"   WARNING: Already visited!")
                continue

            # ============================================================
            # 4. LLM 콜: 현재까지 컨텍스트 + 새 문서로 추론
            # ============================================================
            current_context += f"\n[Document {next_doc_idx}: {next_doc['title']}]\n"
            current_context += next_doc['content']

            llm_response = self.llm.call(
                question=question,
                current_context=current_context,
                step=step
            )

            answers.append({
                "step": step,
                "document": next_doc['title'],
                "finding": llm_response['finding'],
                "confidence": llm_response['confidence']
            })

            # ============================================================
            # 5. 상태 업데이트
            # ============================================================
            visited_mask[next_doc_idx] = 1

            # 최종 답 나왔으면 종료
            if llm_response['next_question'] is None:
                print(f"\n→ LLM has final answer: {llm_response['finding']}")
                break

        # ================================================================
        # 최종 결과 요약
        # ================================================================
        print(f"\n{'='*70}")
        print(f"[FINAL RESULT]")
        print(f"{'='*70}")
        print(f"Question: {question}")
        print(f"\nReasoning Path:")
        for ans in answers:
            print(f"  Step {ans['step']}: {ans['document']} → {ans['finding']}")

        final_answer = answers[-1]['finding'] if answers else "No answer"
        print(f"\nFinal Answer: {final_answer}")
        print(f"LLM Calls: {self.llm.call_count}")
        print(f"Documents Read: {int(np.sum(visited_mask))}/{len(docs)}")

        return {
            "final_answer": final_answer,
            "reasoning_path": answers,
            "llm_calls": self.llm.call_count,
            "docs_read": int(np.sum(visited_mask))
        }


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # 초기화
    rl_policy = MockRLPolicy()
    llm = MockLLM()
    agent = HierarchicalQAAgent(rl_policy, llm)

    # 실행
    result = agent.run(
        question=EXAMPLE_DATA["question"],
        docs=EXAMPLE_DATA["retrieved_documents"],
        max_steps=5
    )

    print(f"\n{'#'*70}")
    print(f"# Summary")
    print(f"{'#'*70}")
    print(f"✓ Answered: {result['final_answer']}")
    print(f"✓ LLM Calls: {result['llm_calls']} (vs 5 without RL guidance)")
    print(f"✓ Docs Read: {result['docs_read']}/{len(EXAMPLE_DATA['retrieved_documents'])}")
