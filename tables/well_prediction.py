from datetime import datetime, timezone

from sqlmodel import Field, SQLModel


class WellPrediction(SQLModel, table=True):
    __tablename__ = "well_predictions"

    well_id         : str   = Field(primary_key=True)
    username        : str   = Field(default='unknown', index=True)

    month_1_before  : float
    month_2_before  : float
    month_3_before  : float
    month_4_before  : float
    month_5_before  : float
    month_6_before  : float
    month_7_before  : float
    month_8_before  : float
    month_9_before  : float
    month_10_before : float
    month_11_before : float
    month_12_before : float

    ks_vol          : float
    flush_vol       : float
    perf_sum        : float
    nkt_vol         : float
    to_lower_perf   : float
    grp_done        : int
    grp_mass        : float
    is_horizontal   : int

    month_1_after   : float
    month_2_after   : float
    month_3_after   : float
    month_4_after   : float
    month_5_after   : float
    month_6_after   : float
    month_7_after   : float
    month_8_after   : float
    month_9_after   : float
    month_10_after  : float
    month_11_after  : float
    month_12_after  : float

    effect          : float
    cumulative      : float

    created_at      : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at      : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
