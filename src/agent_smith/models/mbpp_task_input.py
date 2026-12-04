from typing import List

from pydantic import BaseModel, Field


class MBPPTaskInput(BaseModel):
    """Input for an MBPP task — provided by the moulinette.

    Your agent receives this as the task definition to solve.
    """

    task_id: int = Field(..., description="MBPP task identifier (integer)")
    task_definition: str = Field(
        ...,
        description=(
            "Natural language description of the function to implement"
        ),
    )
    function_definition: str = Field(
        ..., description="Function signature (e.g., 'def solve(nums):')"
    )
    test_imports: List[str] = Field(
        default_factory=list,
        description="Import statements needed to run the public tests",
    )
    test_list: List[str] = Field(
        default_factory=list,
        description="Public test assertions the solution must pass",
    )
