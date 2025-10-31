import asyncio
import json
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

_last_namespace = {}

class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool

def generate_correct_lr_schedule():
    """Generate the correct learning rate schedule for grading."""
    import numpy as np
    
    initial_lr = 0.001
    target_lr = 0.1
    warmup_steps = 100
    total_steps = 1000
    restart_step = 500
    
    lrs = []
    
    for step in range(total_steps):
        if step < warmup_steps:
            # Linear warmup
            lr = initial_lr + (target_lr - initial_lr) * step / warmup_steps
        elif step < restart_step:
            # First cosine annealing phase
            progress = (step - warmup_steps) / (restart_step - warmup_steps)
            lr = 0.5 * target_lr * (1 + np.cos(np.pi * progress))
        else:
            # Second cosine annealing phase after restart
            progress = (step - restart_step) / (total_steps - restart_step)
            lr = 0.5 * target_lr * (1 + np.cos(np.pi * progress))
        
        lrs.append(lr)
    
    return lrs

def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    Variables persist across calls so submit_answer can access them.
    """
    
    global _last_namespace
    
    try:
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, _last_namespace, _last_namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        _last_namespace = {}  # Reset on error
        return {"result": None, "error": str(e)}

def submit_answer_tool(answer: Any = None) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    If no answer provided or is a variable name, extracts from python_expression namespace.
    """
    global _last_namespace
    
    # Case 1: Empty/None - try common variable names
    if answer is None or answer == {} or answer == "":
        for var_name in ['result', 'lr_schedule', 'learning_rates', 'schedule', 'lrs', 'answer']:
            if var_name in _last_namespace and _last_namespace[var_name] is not None:
                answer = _last_namespace[var_name]
                break
    
    # Case 2: String that looks like a variable name (not a serialized list)
    elif isinstance(answer, str):
        # Check if it's a variable name (single word, no brackets)
        if answer.isidentifier() and answer in _last_namespace:
            # It's a variable name - extract the actual value
            answer = _last_namespace[answer]
        # Otherwise it might be a serialized list - let grader handle it
    
    return {"answer": answer, "submitted": True}


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
        )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        assert (
                            isinstance(tool_input, dict) and "expression" in tool_input
                        )
                        if verbose:
                            print("\nInput:")
                            print("```")
                            for line in tool_input["expression"].split("\n"):
                                print(f"{line}")
                            print("```")
                        result = handler(tool_input["expression"])
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == "submit_answer":
                            # Handle both dict and direct value submissions
                        if isinstance(tool_input, dict) and "answer" in tool_input:
                            answer_value = tool_input["answer"]
                        elif isinstance(tool_input, dict):
                            # If it's a dict but no "answer" key, treat the whole dict as the answer
                            answer_value = tool_input
                        else:
                            # Direct value submission
                            answer_value = tool_input
                        
                        result = handler(answer_value)
                        submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None

def grade_lr_schedule(submitted, expected):
    """
    Grade the submitted learning rate schedule with restart support.
    
    Returns: (success: bool, reason: str)
    """
    import numpy as np
    import json
    
    # Check if result is None
    if submitted is None:
        return False, "No answer submitted"
    
    # Handle string inputs (JSON or variable names)
    if isinstance(submitted, str):
        try:
            submitted = json.loads(submitted)
        except json.JSONDecodeError:
            return False, f"Could not parse string as JSON: {submitted[:100]}"
    
    # If dict, try to extract the learning rates
    if isinstance(submitted, dict):
        # Common keys that might contain the schedule
        possible_keys = ['learning_rates', 'lrs', 'schedule', 'lr_schedule', 'rates', 'values', 'result']
        for key in possible_keys:
            if key in submitted:
                submitted = submitted[key]
                break
        else:
            if len(submitted) == 1:
                submitted = list(submitted.values())[0]
            else:
                return False, f"Expected list or dict with learning rates, got dict with keys: {list(submitted.keys())}"
    
    # Check if it's a list
    if not isinstance(submitted, list):
        return False, f"Expected list, got {type(submitted).__name__}"
    
    # Check length
    if len(submitted) != 1000:
        return False, f"Expected 1000 values, got {len(submitted)}"
    
    # Check all values are numbers
    try:
        submitted = [float(x) for x in submitted]
    except (TypeError, ValueError):
        return False, "List contains non-numeric values"
    
    # Convert to numpy for easier comparison
    submitted = np.array(submitted)
    expected = np.array(expected)
    
    # Check start point
    if abs(submitted[0] - 0.001) > 1e-5:
        return False, f"First LR should be 0.001, got {submitted[0]:.6f}"
    
    # Check warmup phase (steps 0-99)
    expected_step_99 = 0.001 + (0.1 - 0.001) * 99 / 100
    if abs(submitted[99] - expected_step_99) > 0.001:
        return False, f"LR at step 99 (end of warmup) should be ~{expected_step_99:.5f}, got {submitted[99]:.5f}"
    
    # Check warmup is approximately linear
    warmup_lrs = submitted[:100]
    warmup_diffs = np.diff(warmup_lrs)
    if not all(warmup_diffs > 0):
        return False, "Warmup phase must be strictly increasing"
    warmup_diff_std = np.std(warmup_diffs)
    if warmup_diff_std > 0.0001:
        return False, f"Warmup not linear enough (std of diffs: {warmup_diff_std:.6f})"
    
    # Check first decay phase (steps 100-499)
    if abs(submitted[100] - 0.1) > 0.005:
        return False, f"LR at step 100 should be ~0.1, got {submitted[100]:.5f}"
    
    first_decay = submitted[100:500]
    if not all(first_decay[i] >= first_decay[i+1] for i in range(len(first_decay)-1)):
        return False, "First cosine decay phase must be monotonically decreasing"
    
    # Check restart point - should jump back up
    if submitted[500] <= submitted[499]:
        return False, f"Expected restart at step 500: LR should increase from {submitted[499]:.5f}, but got {submitted[500]:.5f}"
    
    # The restart should go back to around target_lr
    if abs(submitted[500] - 0.1) > 0.01:
        return False, f"Restart at step 500 should be near 0.1, got {submitted[500]:.5f}"
    
    # Check second decay phase (steps 500-999)
    second_decay = submitted[500:]
    if not all(second_decay[i] >= second_decay[i+1] for i in range(len(second_decay)-1)):
        return False, "Second cosine decay phase must be monotonically decreasing"
    
    # Check final value
    if submitted[999] > 0.001:
        return False, f"Final LR should be near 0, got {submitted[999]:.6f}"
    
    # Spot check some cosine values in first phase
    progress_250 = (250 - 100) / (500 - 100)
    expected_250 = 0.5 * 0.1 * (1 + np.cos(np.pi * progress_250))
    if abs(submitted[250] - expected_250) > 0.005:
        return False, f"Cosine value at step 250 incorrect: expected ~{expected_250:.5f}, got {submitted[250]:.5f}"
    
    # Spot check some cosine values in second phase
    progress_750 = (750 - 500) / (1000 - 500)
    expected_750 = 0.5 * 0.1 * (1 + np.cos(np.pi * progress_750))
    if abs(submitted[750] - expected_750) > 0.005:
        return False, f"Cosine value at step 750 incorrect: expected ~{expected_750:.5f}, got {submitted[750]:.5f}"
    
    # Overall MSE check (more lenient than before)
    mse = np.mean((submitted - expected) ** 2)
    if mse > 0.0001:
        return False, f"Schedule differs too much from expected (MSE: {mse:.6f})"
    
    return True, "Correct!"


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: Any,
    verbose: bool = False,
) -> tuple[int, bool, Any, str]:
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=20,
        verbose=verbose,
    )

    success, reason = grade_lr_schedule(result, expected_answer)


    if success:
        print(f"✓ Run {run_id}: SUCCESS")
    else:
        print(f"✗ Run {run_id}: FAILURE - {reason}")
        
    return run_id, success, result, reason


async def main(concurrent: bool = True):
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Will be passed to exec(). Use print() to output something. Returns stdout. ",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }
    print("Generating correct LR schedule with restart...")
    expected_answer = generate_correct_lr_schedule()
    print(f"✓ Generated schedule: {len(expected_answer)} steps")
    print(f"  First LR: {expected_answer[0]:.6f}")
    print(f"  LR at step 100: {expected_answer[99]:.6f}")
    print(f"  LR at restart (step 500): {expected_answer[500]:.6f}")
    print(f"  Final LR: {expected_answer[999]:.6f}")


    num_runs = 20
    prompt = """
Implement a learning rate scheduler with the following behavior:

Parameters:
- initial_lr = 0.001
- target_lr = 0.1
- warmup_steps = 100
- total_steps = 1000
- restart_step = 500

Requirements:
1. Linear warmup: Linearly increase from initial_lr to target_lr over first 100 steps
2. Cosine annealing decay: After warmup (steps 100-499), decay the learning rate using cosine annealing
3. Warm restart: At step 500, restart the learning rate back to target_lr and apply cosine annealing again until the end

where progress goes from 0 to 1 over each decay phase.

Important:
- Steps 0-99: Linear warmup from 0.001 to 0.1
- Steps 100-499: First cosine decay from 0.1 down
- Step 500: Restart to 0.1 (warm restart)
- Steps 500-999: Second cosine decay from 0.1 down to near-zero

Return a list of exactly 1000 learning rate values.

Use python_expression to implement this. The variable will be automatically submitted.
"""
        
    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            expected_answer=expected_answer,
            verbose=False,
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes
    successes = sum(1 for _, success, _, _ in results if success)

    # Calculate and display pass rate
    failure_reasons = {}
    for _, success, _, reason in results:
        if not success:
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    # Display results
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    
    if failure_reasons:
        print(f"\nFailure Breakdown:")
        for reason, count in failure_reasons.items():
            print(f"  - {reason}: {count} times")
    
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main(concurrent=True))