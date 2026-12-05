"""
The crews: the agents and tasks working together, and how the work flows.

crew is the Day 14 workflow with a manager. memory_crew is a demo: it's asked
a name that only the first crew was told, which it can know only from memory.
"""

from crewai import Crew, Process
from crewai.memory.unified_memory import Memory

from crew_agent.agents import coder, researcher, reviewer
from crew_agent.embeddings import EMBEDDER
from crew_agent.llm import llm, manager_llm
from crew_agent.tasks import coding_task, memory_task, research_task, review_task

# One memory for both crews, kept in .crew-memory between runs. The embedder
# turns what's saved into vectors, so memories that match a later task can be
# found. The model decides what's worth saving.
#
# Not memory=True on each crew: that files each agent's memories under its
# own role, and an agent only searches its own. The memory crew's researcher
# then can't see what the first crew's manager saved. Both defaults also need
# replacing: without llm and embedder, Memory uses OpenAI's hosted services
memory = Memory(llm=llm, embedder=EMBEDDER)

crew = Crew(
    agents=[researcher, coder, reviewer],
    tasks=[research_task, coding_task, review_task],
    # CrewAI creates a manager agent that runs each task, in the order listed,
    # by handing it to the worker it chooses. It uses manager_llm to decide
    process=Process.hierarchical,
    manager_llm=manager_llm,
    memory=memory,
    verbose=True,
)

# One task, so there's nothing to coordinate: no manager
memory_crew = Crew(
    agents=[researcher],
    tasks=[memory_task],
    memory=memory,
    verbose=True,
)
