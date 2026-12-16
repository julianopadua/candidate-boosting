import numpy as np
import pytest
from candidate_boosting.reporting import corrected_interval


def test_corrected_interval_matches_hand_formula():
    from scipy.stats import t
    d=np.array([1.,2.,3.,4.,5.]);result=corrected_interval(d,.25)
    se=np.sqrt((.2+.25)*2.5)
    assert result['mean_difference']==3
    assert result['corrected_se']==pytest.approx(se)
    assert result['ci_low']==pytest.approx(3-t.ppf(.975,4)*se)
    assert result['ci_high']==pytest.approx(3+t.ppf(.975,4)*se)
