from pydantic import BaseModel, Field

class SensorData(BaseModel):
    vibration_rms: float = Field(..., example=0.52)
    temperature_motor: float = Field(..., example=75.3)
    current_phase_avg: float = Field(..., example=12.1)
    pressure_level: float = Field(..., example=4.8)
    rpm: float = Field(..., example=3200.0)
    hours_since_maintenance: float = Field(..., example=120.0)
    ambient_temp: float = Field(..., example=22.5)
    machine_type: str = Field(..., example="TypeA")
    operating_mode: str = Field(..., example="normal")

class PredictionResponse(BaseModel):
    failure_within_24h: int
    probability: float
    risk_level: str
    model_used: str