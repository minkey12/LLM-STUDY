# Session Notes: Agent Classical Paradigms Implementation

## Session Overview
- **Date**: 2026-03-01
- **Focus**: Chapter 4 - Intelligent Agent Classical Paradigms Construction
- **Status**: Completed ReAct, Plan-and-Solve, and Reflection implementations.

## 1. Environment & Base Client (`HelloAgentsLLM`)
- **Action**: Configured Python environment and installed `openai`, `python-dotenv`, `google-search-results`.
- **Debugging**: Fixed `.env` loading issue using `load_dotenv(override=True)` in `llm_client.py`.
- **Learned**: The importance of excluding API keys from source code and using environment variables.

## 2. ReAct Paradigm (`react_agent.py`)
- **Implementation**: Built a dynamic loop: `Thought -> Action -> Observation`.
- **Tools**: Integrated `SerpApi` for real-time web search.
- **Key Observation**: The agent correctly identified the need to search for "Huawei's latest phone" and dynamically adjusted its second search based on results (HarmonyOS 6 vs 4.0).
- **Refinement**: Discussed the risk of "self-simulated hallucinations" where the LLM writes its own observations.

## 3. Plan-and-Solve Paradigm (`plan_and_solve_agent.py`)
- **Implementation**: Separated logic into `Planner` (generates total plan) and `Executor` (executes step-by-step).
- **Test Case**: Successfully solved the "Apple Store Sales" math problem.
- **Learned**: This paradigm is more stable for logic-heavy, deterministic tasks.

## 4. Reflection Paradigm (`reflection_agent.py`)
- **Implementation**: Created an iterative loop: `Execution -> Reflection -> Refinement`.
- **Case Study**: Improved a "Finding Prime Numbers" function from a naive trial division to the Sieve of Eratosthenes.
- **Learned**: How to prompt the LLM to act as an "extremely strict code reviewer" to drive optimization.

## Student Progress & Insights
- **Confidence Level**: High in basic Agent loop implementation.
- **Next Steps**: Transitioning to **Chapter 5: Multi-Agent Systems (MAS)**.
- **Question for next time**: How to coordinate multiple specialized agents instead of one general-purpose agent?
