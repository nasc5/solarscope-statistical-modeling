from __future__ import annotations

import math

from scipy.stats import norm


def compare_conversion_rates(control_success:int, control_total:int, treatment_success:int, treatment_total:int)->dict:
    if min(control_success,control_total,treatment_success,treatment_total)<0 or control_total==0 or treatment_total==0:
        raise ValueError('Contagens devem ser não negativas e totais positivos.')
    if control_success>control_total or treatment_success>treatment_total:
        raise ValueError('Sucessos não podem exceder o total.')
    p1=control_success/control_total; p2=treatment_success/treatment_total
    pooled=(control_success+treatment_success)/(control_total+treatment_total)
    se=math.sqrt(pooled*(1-pooled)*(1/control_total+1/treatment_total))
    z=0.0 if se==0 else (p2-p1)/se; p_value=float(2*norm.sf(abs(z)))
    se_unpooled=math.sqrt(p1*(1-p1)/control_total+p2*(1-p2)/treatment_total)
    return {'control_rate':p1,'treatment_rate':p2,'absolute_lift':p2-p1,'relative_lift':None if p1==0 else (p2-p1)/p1,'z_statistic':z,'p_value_two_sided':p_value,'ci95_low':(p2-p1)-1.96*se_unpooled,'ci95_high':(p2-p1)+1.96*se_unpooled,'interpretation':'Efeito estimado; significância estatística não implica relevância prática.'}
