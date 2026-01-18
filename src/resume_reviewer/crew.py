from crewai import Agent, Crew, Task
from crewai.project import CrewBase, agent, task, crew
from pathlib import Path

from pydantic import BaseModel,Field
from typing import List, Optional


class ResumePoints(BaseModel):
    # Basic overview
    professional_summary: str = Field(
        description="Concise professional summary of the candidate"
    )

    # Education
    education: List[str] = Field(
        description="List of education qualifications (degree, institution, year if available)"
    )

    experience_summary: str = Field(
        description="Summary of work experience and roles"
    )

    # Skills
    key_skills: List[str] = Field(
        description="Core technical and professional skills identified in the resume"
    )

    missing_or_weak_skills: List[str] = Field(
        description="Skills missing or weak compared to the job description"
    )

    # Resume quality
    strengths: List[str] = Field(
        description="Key strengths of the resume"
    )

    improvement_areas: List[str] = Field(
        description="Specific areas where the resume can be improved"
    )

    # Final recommendation
    final_recommendation: str = Field(
        description="Final actionable resume improvement advice"
    )

    resume_score: Optional[int] = Field(
        description="Overall resume quality score out of 10",
        ge=1,
        le=10
    )

@CrewBase
class ResumeReviewCrew:
    BASE_DIR = Path(__file__).parent
    # agents_config = "agents.yaml"
    # tasks_config = "tasks.yaml"
    agents_config = str(BASE_DIR / "config" / "agents.yaml")
    tasks_config = str(BASE_DIR / "config" / "tasks.yaml")

    @agent
    def resume_reviewer(self) -> Agent:
        return Agent(
            config=self.agents_config["resume_reviewer"],
            verbose=True
        )

    @agent
    def skill_matcher(self) -> Agent:
        return Agent(
            config=self.agents_config["skill_matcher"],
            verbose=True
        )

    @agent
    def final_recommender(self) -> Agent:
        return Agent(
            config=self.agents_config["final_recommender"],
            verbose=True
        )

    @task
    def resume_review_task(self) -> Task:
        return Task(config=self.tasks_config["resume_review_task"])

    @task
    def skill_matching_task(self) -> Task:
        return Task(config=self.tasks_config["skill_matching_task"])

    @task
    def final_recommendation_task(self) -> Task:
        return Task(config=self.tasks_config["final_recommendation_task"],
                    output_file="recomendation.json",
                    output_json=ResumePoints)

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[
                self.resume_reviewer(),
                self.skill_matcher(),
                self.final_recommender()
            ],
            tasks=[
                self.resume_review_task(),
                self.skill_matching_task(),
                self.final_recommendation_task()
            ],
            verbose=True,
            memory=False,
            task_output_storage=False
        )
