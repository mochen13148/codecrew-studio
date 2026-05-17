# 核心功能: 在CrewAI中定义Agent和Task，并通过Crew管理执行流程

import os
import sys

os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8', errors='replace')

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from tools.codeInterpreterTool import codeInterpreterTool
from tools.fileSearchTool import fileSearchTool
from tools.ragSearchTool import ragSearchTool


@CrewBase
class CrewtestprojectCrew():
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    def __init__(self, model, progress_callback=None):
        self.model = model
        self.progress_callback = progress_callback
        self._completed_task_count = 0

    def _handle_task_finished(self, _task_output):
        self._completed_task_count += 1
        stage_by_completed_count = {
            1: 'qa',
            2: 'chief',
            3: 'done',
        }
        if self.progress_callback:
            self.progress_callback(stage_by_completed_count.get(self._completed_task_count, 'done'))

    @agent
    def senior_engineer_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['senior_engineer_agent'],
            verbose=False,
            llm=self.model,
            tools=[ragSearchTool],
        )

    @agent
    def qa_engineer_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['qa_engineer_agent'],
            verbose=False,
            llm=self.model,
            tools=[codeInterpreterTool, fileSearchTool],
        )

    @agent
    def chief_qa_engineer_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['chief_qa_engineer_agent'],
            verbose=False,
            llm=self.model,
        )

    @task
    def code_task(self) -> Task:
        return Task(
            config=self.tasks_config['code_task'],
        )

    @task
    def review_task(self) -> Task:
        return Task(
            config=self.tasks_config['review_task'],
        )

    @task
    def evaluate_task(self) -> Task:
        return Task(
            config=self.tasks_config['evaluate_task'],
            output_file='gameCode.py',
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=False,
            task_callback=self._handle_task_finished,
        )


if __name__ == "__main__":
    from model.factory import get_crewai_llm

    inputs = {"game": "用python写一个简洁的贪吃蛇游戏"}
    result = CrewtestprojectCrew(get_crewai_llm()).crew().kickoff(inputs=inputs)
    print(result)


