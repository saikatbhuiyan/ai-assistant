from state import (
    add_action,
    can_continue,
    create_state,
    finish,
    next_step,
    record_observation,
)


async def run_agent_loop(
    user_request, planner, execute_action, format_answer, tools, tool_registry
):
    """
    Plans and runs one action at a time until the planner says "finish".

    Args:
        user_request (str): The user's question.
        planner: planner(state, tools) returns the next action.
        execute_action: async execute_action(action, state, tool_registry)
            returns the observation.
        format_answer: format_answer(state) returns the reply for the user.
        tools (list): The tools the planner can choose from.
        tool_registry (dict): From create_tool_registry().

    Returns:
        dict: The final state. "finished" is False if the step limit stopped
        the loop; "final_answer" is filled in either way.
    """
    state = create_state(user_request)

    while can_continue(state):
        try:
            action = planner(state, tools)
        except ValueError as error:
            # The model's reply was unusable. Ask again, using up a step
            # so that this can't repeat forever
            print("Planner reply was unusable:", error)
            next_step(state)
            continue

        print("Planner selected:", action)

        if action["tool"] == "finish":
            finish(state, format_answer(state))
            break

        try:
            observation = await execute_action(action, state, tool_registry)
        except Exception as error:
            # An unknown tool, bad arguments or a timeout. Recorded like any
            # result, so the planner can see it and choose again
            observation = f"Error: {error}"

        print("Observation:", observation)

        add_action(state, action)
        record_observation(state, action, observation)
        next_step(state)

    if not state["finished"]:
        state["final_answer"] = (
            f"I stopped after {state['max_steps']} steps, so this may be "
            f"incomplete.\n{format_answer(state)}"
        )

    return state
