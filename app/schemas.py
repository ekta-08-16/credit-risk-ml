from typing import Optional
from pydantic import BaseModel, Field

class Borrower(BaseModel):
    utilization: float = Field(..., ge=0, description="Revolving utilization of unsecured lines")
    age: int = Field(..., ge=18, le=110)
    past_due_30_59: int = Field(..., ge=0)
    past_due_60_89: int = Field(..., ge=0)
    times_90_days_late: int = Field(..., ge=0)
    debt_ratio: float = Field(..., ge=0)
    monthly_income: Optional[float] = Field(None, ge=0)
    open_credit_lines: int = Field(..., ge=0)
    real_estate_loans: int = Field(..., ge=0)
    dependents: Optional[int] = Field(None, ge=0)