from pydantic import BaseModel, Field


class EvalRunRequest(BaseModel):
    dataset: str = Field(..., description="dataset name, for example fermi")
    split: str = Field(default="dev", description="dataset split such as train / dev / test")
    model: str = Field(..., description="model name used for evaluation")
    limit: int = Field(default=10, ge=1, le=200, description="maximum number of evaluated samples")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="sampling temperature during evaluation")
