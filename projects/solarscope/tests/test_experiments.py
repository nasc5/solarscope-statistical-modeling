import pytest

from projects.solarscope.src.experiments import compare_conversion_rates
from projects.solarscope.src.monitoring import population_stability_index


def test_ab_test_reports_effect_and_pvalue():
    result=compare_conversion_rates(100,1000,130,1000)
    assert result['absolute_lift']>0 and 0<=result['p_value_two_sided']<=1
def test_psi_detects_shift():
    ref=list(range(100)); cur=list(range(100,200))
    assert population_stability_index(ref,cur)['status']=='significant_drift'
def test_invalid_ab_counts():
    with pytest.raises(ValueError): compare_conversion_rates(10,5,1,10)
